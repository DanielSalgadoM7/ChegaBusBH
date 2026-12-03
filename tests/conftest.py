import tempfile
from datetime import datetime

import pandas as pd
import pytest

from chegabus import db
from chegabus.gtfs import load_patterns
from chegabus.ml.registry import ModelRegistry
from chegabus.ml.segments import build_trips
from chegabus.ml.speed_index import RecentSpeedIndex
from chegabus.ml.train import train_bundle
from chegabus.simulator.synthetic import seed_database

from .helpers import build_live_frames, new_env


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("world")
    engine = db.make_engine(f"sqlite:///{root}/world.db")
    pos = seed_database(engine, start=datetime(2026, 11, 2), n_days=14, trips_per_day=12)
    patterns = load_patterns(engine)
    data = build_trips(pos, patterns)
    idx = RecentSpeedIndex()
    idx.bulk_load(data.speed_obs)
    survey, boarding = pd.read_sql("select * from survey", engine), pd.read_sql("select * from boarding", engine)
    res = train_bundle(data, patterns, idx, survey, boarding, test_days=3, val_days=3, n_estimators=150)
    registry = ModelRegistry(str(root / "registry"))
    v = registry.register(res.bundle, res.report, {"cutoff": "2026-11-16"})
    registry.promote(v)
    return {"engine": engine, "pos": pos, "patterns": patterns, "data": data, "idx": idx, "res": res,
            "registry": registry, "version": v}


@pytest.fixture(scope="session")
def live_frames():
    return build_live_frames()


@pytest.fixture
def env(tmp_path, world, live_frames):
    frames, times, _ = live_frames
    return new_env(tmp_path, world["registry"], frames, times)


@pytest.fixture
def warm_env(env):
    env.run(20)
    return env
