"""Worker de ingestão (RF06, RF07, RNF02): coleta a cada 20 s, valida, grava no cache e no histórico."""
from __future__ import annotations

import logging
import time
from datetime import datetime

import pandas as pd
from sqlalchemy import insert

from .. import db
from ..config import Settings, get_settings
from .pbh_client import PBHError, parse_realtime_csv
from .validation import validate_batch

log = logging.getLogger("chegabus.ingestion")


class IngestionWorker:
    def __init__(self, engine, cache, fetch_text, line_map: dict | None = None,
                 settings: Settings | None = None, direction_map: dict | None = None):
        """fetch_text: callable sem argumentos que devolve o CSV (PBHClient.fetch_text ou simulador)."""
        self.engine, self.cache, self.fetch_text = engine, cache, fetch_text
        self.line_map = line_map or {}
        self.s = settings or get_settings()
        self.direction_map = direction_map or {1: 0, 2: 1}   # sentido PBH -> direction_id GTFS
        self.discard_counts: dict[str, int] = {}

    def run_cycle(self, now: datetime | None = None) -> dict:
        t0 = time.perf_counter()
        now_ts = pd.Timestamp(now or datetime.now())
        stat = {"ok": False, "n_read": 0, "n_valid": 0, "n_discarded": 0}
        try:
            df = parse_realtime_csv(self.fetch_text())
        except PBHError as exc:
            log.warning("ingestão falhou: %s", exc)
            stat["error"] = str(exc)
            return stat
        except Exception as exc:  # qualquer outra falha de rede/parsing
            log.warning("ingestão falhou (inesperado): %s", exc)
            stat["error"] = str(exc)
            return stat

        stat["n_read"] = len(df)
        prev = {k: v for k, v in self.cache.hgetall("positions").items()}
        ok, bad = validate_batch(df, prev, self.s.bh_bbox, self.s.max_speed_kmh, now=now_ts)
        for reason, n in bad.reason.value_counts().items():
            self.discard_counts[reason] = self.discard_counts.get(reason, 0) + int(n)
        if len(bad):
            log.info("descartadas %d leituras: %s", len(bad), bad.reason.value_counts().to_dict())
        ok = ok.copy()
        ok["line_number"] = ok.line_code.map(lambda c: self.line_map.get(c, c))
        ok["direction"] = ok.direction.map(lambda d: self.direction_map.get(int(d), int(d)) if pd.notna(d) else None)
        ok["speed"] = ok.speed.fillna(0.0)
        stat["n_valid"], stat["n_discarded"] = len(ok), len(bad)

        if len(ok):
            latest = ok.sort_values("ts").drop_duplicates("vehicle_id", keep="last")
            self.cache.hset_many("positions", {
                r.vehicle_id: {"ts": r.ts.value / 1e9, "lat": r.lat, "lon": r.lon, "speed": r.speed,
                               "line_number": r.line_number, "direction": r.direction}
                for r in latest.itertuples()})
            rows = ok[["ts", "vehicle_id", "line_code", "line_number", "direction", "lat", "lon", "speed"]]
            rows = db.records(rows)
            with self.engine.begin() as conn:     # gravação em lote
                conn.execute(insert(db.positions), rows)
            self.cache.set("ingest:last_ok", now_ts.value / 1e9)
        dur = time.perf_counter() - t0
        stat.update(ok=True, duration_s=dur)
        with self.engine.begin() as conn:
            conn.execute(insert(db.cycle_stats).values(ts=now_ts.to_pydatetime(), duration_s=dur,
                                                       n_read=stat["n_read"], n_valid=len(ok), n_discarded=len(bad)))
        return stat

    def run_forever(self):  # pragma: no cover - loop de produção
        while True:
            start = time.monotonic()
            self.run_cycle()
            time.sleep(max(0.0, self.s.ingest_interval_s - (time.monotonic() - start)))
