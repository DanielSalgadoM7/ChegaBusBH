# utilitários de teste: simulação reproduzido pelo servidor simulado da PBH
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd
from fastapi.testclient import TestClient

from chegabus import db
from chegabus.api.main import create_app
from chegabus.cache import MemoryCache
from chegabus.config import Settings
from chegabus.gtfs import import_gtfs, parse_gtfs
from chegabus.inference.worker import InferenceWorker
from chegabus.ingestion.worker import IngestionWorker
from chegabus.ml.registry import ModelRegistry
from chegabus.simulator.pbh_server import ReplayServer, frame_to_csv
from chegabus.simulator.synthetic import ROUTES, build_gtfs, simulate_positions, write_gtfs_dir

LINE_MAP = {f"C{r[0]}": r[0] for r in ROUTES}
_GTFS = {}


def gtfs_data():
    if "d" not in _GTFS:
        with tempfile.TemporaryDirectory() as tmp:
            write_gtfs_dir(tmp, build_gtfs())
            _GTFS["d"] = parse_gtfs(tmp)
    return _GTFS["d"]


class Clock:
    def __init__(self, t):
        self.t = t

    def now(self):
        return self.t


def build_live_frames(day=datetime(2026, 11, 25), n_frames=45, seed=99):
    """Quadros de 20 s com a frota simulada num horário de circulação intensa."""
    pos = simulate_positions(day, 1, trips_per_day=8, seed=seed)
    pos["bucket"] = ((pos.ts - pd.Timestamp(day)) / pd.Timedelta(seconds=20)).astype(int)
    pos = pos[(pos.ts.dt.hour >= 7) & (pos.ts.dt.hour < 19)]
    cnt = pos.groupby("bucket").vehicle_id.nunique()
    roll = cnt.rolling(n_frames).min().shift(-(n_frames - 1))       # janela com frota estável
    start = int(roll.idxmax()) if roll.notna().any() else int(cnt.idxmax())
    frames, times = [], []
    for k in range(start, start + n_frames):
        frames.append(frame_to_csv(pos[pos.bucket == k]))
        times.append(day + timedelta(seconds=20 * (k + 1)))
    return frames, times, pos[(pos.bucket >= start) & (pos.bucket < start + n_frames)]


@dataclass
class Env:
    engine: object
    cache: MemoryCache
    server: ReplayServer
    ingest: IngestionWorker
    infer: InferenceWorker
    clock: Clock
    client: TestClient
    times: list
    settings: Settings
    registry: ModelRegistry

    def cycle(self, k: int):
        self.clock.t = self.times[k]
        a = self.ingest.run_cycle(self.times[k])
        b = self.infer.run_cycle(self.times[k])
        return a, b

    def run(self, n: int):
        return [self.cycle(k) for k in range(n)]


def new_env(tmp_path, registry: ModelRegistry, frames, times, geocoder=None) -> Env:
    s = Settings(log_every_n_cycles=1)
    engine = db.make_engine(f"sqlite:///{tmp_path}/env.db")
    db.init_db(engine)
    import_gtfs(engine, gtfs_data())
    cache = MemoryCache()
    server = ReplayServer(frames)
    clock = Clock(times[0])
    ingest = IngestionWorker(engine, cache, server.fetch_text, LINE_MAP, s)
    infer = InferenceWorker(engine, cache, registry, s)
    app = create_app(engine=engine, cache=cache, now_fn=clock.now, geocoder=geocoder, registry=registry, static_refresh_s=0)
    return Env(engine, cache, server, ingest, infer, clock, TestClient(app), times, s, registry)
