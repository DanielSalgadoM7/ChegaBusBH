# Worker de IA: a cada 20 s aplica o modelo ativo às posições recentes e pré-calcula as previsões
from __future__ import annotations

import logging
import time
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import insert, select

from .. import db
from ..calendar_utils import band_and_daytype, series_epoch, to_epoch
from ..config import Settings, get_settings
from ..gtfs import gtfs_version, load_patterns, load_regionais
from ..ml.predictor import predict_cumulative
from ..ml.registry import ModelRegistry
from ..ml.speed_index import RecentSpeedIndex

log = logging.getLogger("chegabus.inference")


class ModelUnavailable(Exception):
    pass


class InferenceWorker:
    def __init__(self, engine, cache, registry: ModelRegistry, settings: Settings | None = None):
        self.engine, self.cache, self.registry = engine, cache, registry
        self.s = settings or get_settings()
        self.patterns, self._gtfs_v = {}, None
        self.bundle, self.version = None, None
        self.speed_index = RecentSpeedIndex(self.s.recent_speed_window_s)
        self._last_added: dict[str, float] = {}
        self.cycle_n = 0

    # --- carga de modelo e GTFS --------------------------------------------
    def _ensure_model(self):
        alias = self.registry.aliases().get("production")
        if not alias:
            raise ModelUnavailable("sem modelo em produção")
        if alias != self.version:
            self.bundle, self.version = self.registry.load("production")
            log.info("modelo ativo: %s", self.version)

    def _ensure_patterns(self):
        v = gtfs_version(self.engine)
        if v != self._gtfs_v:
            self.patterns = load_patterns(self.engine, load_regionais(self.s.regionais_csv))
            self._gtfs_v = v

    def warm_speed_index(self, now: datetime):
        """Reconstrói a velocidade recente a partir do histórico (últimos 15 min) ao iniciar o worker."""
        self._ensure_patterns()
        q = select(db.positions).where(db.positions.c.ts >= now - timedelta(seconds=self.s.recent_speed_window_s),
                                       db.positions.c.ts <= now)
        df = pd.read_sql(q, self.engine)
        for r in df.itertuples():
            pat = self.patterns.get((str(r.line_number), int(r.direction))) if r.direction is not None else None
            if pat is None:
                continue
            s, off = pat.shape.project(np.array([r.lat]), np.array([r.lon]))
            if off[0] <= self.s.max_off_route_m:
                seg = int(np.clip(np.searchsorted(pat.stop_dist, s[0], side="right") - 1, 0, pat.n_stops - 2))
                self.speed_index.add(pat.number, pat.direction, seg, to_epoch(r.ts), r.speed)

    # --- ciclo -----------------------------------------------------------------
    def run_cycle(self, now: datetime | None = None) -> dict:
        t0 = time.perf_counter()
        now = now or datetime.now()
        now_e = to_epoch(now)
        stat = {"ok": False, "vehicles": 0, "stale": 0, "predictions": 0}
        try:
            self._ensure_model()
            self._ensure_patterns()
            veh_rows, meta = [], {}
            for vid, p in self.cache.hgetall("positions").items():
                if now_e - p["ts"] > self.s.stale_position_s:      # dado desatualizado: sem ETA de IA
                    stat["stale"] += 1
                    continue
                if p.get("direction") is None:
                    continue
                pat = self.patterns.get((str(p["line_number"]), int(p["direction"])))
                if pat is None:
                    continue
                s, off = pat.shape.project(np.array([p["lat"]]), np.array([p["lon"]]))
                if off[0] > self.s.max_off_route_m:
                    continue
                i = len(veh_rows)
                veh_rows.append((i, pat.number, pat.direction, p["ts"], float(s[0])))
                meta[i] = (vid, pat)
                if p["ts"] > self._last_added.get(vid, 0):          # alimenta a velocidade recente por segmento
                    seg = int(np.clip(np.searchsorted(pat.stop_dist, s[0], side="right") - 1, 0, pat.n_stops - 2))
                    self.speed_index.add(pat.number, pat.direction, seg, p["ts"], p.get("speed", 0))
                    self._last_added[vid] = p["ts"]
            stat["vehicles"] = len(veh_rows)
            veh = pd.DataFrame(veh_rows, columns=["i", "route", "direction", "t", "s"])
            cum = predict_cumulative(self.bundle, self.patterns, self.speed_index, veh, settings=self.s)
            band, dtp = band_and_daytype(now_e)
            load = {}
            if len(veh):
                labels = self.bundle.predict_load(veh.route.values, veh.direction.values,
                                                  np.full(len(veh), band), np.full(len(veh), dtp))
                load = dict(zip(veh.i, labels))
            by_stop, log_rows = defaultdict(list), []
            for r in cum.itertuples():
                vid, pat = meta[r.i]
                stop_id = pat.stop_ids[r.target_seq]
                pid = f"{vid}:{stop_id}:{int(now_e)}"
                by_stop[stop_id].append({
                    "prediction_id": pid, "vehicle_id": vid, "route": pat.number, "direction": pat.direction,
                    "p10": round(float(r.p10), 2), "p50": round(float(r.p50), 2), "p90": round(float(r.p90), 2),
                    "lotacao": load.get(r.i, "Média"), "low_conf": bool(r.low_conf), "issued": now_e,
                    "model_version": self.version})
                if self.cycle_n % self.s.log_every_n_cycles == 0 and r.target_seq - 1 <= 3:
                    log_rows.append({"prediction_id": pid, "issued_ts": now, "vehicle_id": vid, "route": pat.number,
                                     "direction": pat.direction, "stop_id": stop_id, "target_seq": int(r.target_seq),
                                     "eta_p10": float(r.p10), "eta_p50": float(r.p50), "eta_p90": float(r.p90),
                                     "lotacao": load.get(r.i, "Média"), "model_version": self.version,
                                     "low_conf": int(r.low_conf)})
            self.cache.set_many({f"pred:{k}": v for k, v in by_stop.items()}, ttl=self.s.pred_ttl_s, now=now_e)
            if log_rows:
                with self.engine.begin() as conn:
                    conn.execute(insert(db.predictions_log), log_rows)
            self.cache.set("inference:ok", True, ttl=self.s.pred_ttl_s, now=now_e)
            self.speed_index.prune(now_e)
            stat.update(ok=True, predictions=len(cum))
        except Exception as exc:           # modelo ausente/erro de inferência: API cai no fallback GTFS
            log.exception("falha no ciclo de inferência: %s", exc)
            self.cache.delete("inference:ok")
            stat["error"] = str(exc)
        self.cycle_n += 1
        stat["duration_s"] = time.perf_counter() - t0
        return stat

    def run_forever(self):  # pragma: no cover
        while True:
            start = time.monotonic()
            self.run_cycle()
            time.sleep(max(0.0, self.s.ingest_interval_s - (time.monotonic() - start)))
