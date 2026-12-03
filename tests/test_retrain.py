# retreino em lote com gate de promoção e rollback; manutenção do histórico.
from datetime import datetime

import pytest

from chegabus import db
from chegabus.jobs.retrain import run_retrain
from chegabus.maintenance import archive_old_positions
from chegabus.ml.registry import ModelRegistry
from chegabus.simulator.synthetic import ROUTES, seed_database


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    root = tmp_path_factory.mktemp("rt")
    eng = db.make_engine(f"sqlite:///{root}/rt.db")
    seed_database(eng, start=datetime(2026, 11, 2), n_days=10, routes=ROUTES[:2], trips_per_day=10)
    return eng, ModelRegistry(str(root / "reg")), datetime(2026, 11, 13)


def test_cti13_gate_promotes_better_and_blocks_worse(world, tmp_path):
    eng, reg = world["engine"], ModelRegistry(str(tmp_path / "reg"))
    kw = dict(now=datetime(2026, 11, 16), weeks=3, test_days=3, val_days=3,
              min_coverage=0.0, min_window_days=0)
    r1 = run_retrain(eng, reg, n_estimators=2, **kw)                  
    assert r1["action"] in ("baseline_only", "promoted") and reg.aliases()["production"] == r1["version"]
    r2 = run_retrain(eng, reg, n_estimators=150, **kw)               
    assert r2["action"] == "promoted" and reg.aliases()["production"] == r2["version"]
    assert reg.aliases()["previous"] == r1["version"]
    r3 = run_retrain(eng, reg, n_estimators=2, **kw)                 
    assert r3["action"] == "kept" and r3["gate"]["reasons"]
    assert reg.aliases()["production"] == r2["version"]
    meta = reg.metadata(r2["version"])
    assert meta["dataset"]["hash"] and "metrics" in meta
    assert reg.rollback() == r1["version"] and reg.aliases()["production"] == r1["version"]


def test_archive_old_positions(small, tmp_path):
    eng, _, _ = small
    files = archive_old_positions(eng, str(tmp_path), now=datetime(2026, 12, 20), keep_days=30)
    assert files
    with eng.connect() as c:
        assert c.execute(db.positions.select().limit(1)).first() is None
