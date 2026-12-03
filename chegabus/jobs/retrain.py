# job de retreino semanal. Uso: python -m chegabus.jobs.retrain"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import select

from .. import db
from ..config import get_settings
from ..gtfs import load_patterns, load_regionais
from ..ml import evaluation as ev
from ..ml.gate import promotion_gate
from ..ml.registry import ModelRegistry
from ..ml.coverage import filter_data
from ..ml.segments import build_trips
from ..ml.speed_index import RecentSpeedIndex
from ..ml.train import train_bundle

log = logging.getLogger("chegabus.retrain")


def run_retrain(engine, registry: ModelRegistry, now: datetime | None = None, weeks: int = 6,
                test_days: float = 7, val_days: float = 7, n_estimators: int = 300, settings=None,
                min_coverage: float | None = None, min_window_days: int | None = None) -> dict:
    cfg = settings or get_settings()
    now = now or datetime.now()
    patterns = load_patterns(engine, load_regionais(cfg.regionais_csv))
    since = now - timedelta(weeks=weeks)
    positions = pd.read_sql(select(db.positions).where(db.positions.c.ts >= since, db.positions.c.ts <= now), engine)
    data = build_trips(positions, patterns, cfg)
    cov = cfg.min_day_coverage if min_coverage is None else min_coverage
    win = cfg.min_window_days if min_window_days is None else min_window_days
    data, sel = filter_data(data, engine, cov, cfg.pilot_lines or None)     # cobertura >= 80%, linhas piloto
    if sel["window_days"] < win:
        raise ValueError(f"janela de dados com cobertura suficiente ({sel['window_days']:.0f} d) menor que o mínimo ({win} d)")
    idx = RecentSpeedIndex(cfg.recent_speed_window_s)
    idx.bulk_load(data.speed_obs)
    survey = pd.read_sql(select(db.survey), engine)
    boarding = pd.read_sql(select(db.boarding), engine)
    res = train_bundle(data, patterns, idx, survey, boarding, cfg, test_days, val_days, n_estimators=n_estimators)

    # compara com a produção nas MESMAS amostras de teste
    prod_df, prod_version = None, None
    try:
        prod_bundle, prod_version = registry.load("production")
        prod_df = ev.score_samples(prod_bundle, patterns, idx, res.test_samples[["i", "trip_id", "route", "direction",
                                   "regional", "t", "s", "target_seq", "y"]])
        common = res.test_samples.merge(prod_df[["i", "target_seq"]], on=["i", "target_seq"])
        cand_df = res.test_samples.merge(common[["i", "target_seq"]], on=["i", "target_seq"])
        prod_df = prod_df.merge(common[["i", "target_seq"]], on=["i", "target_seq"])
    except FileNotFoundError:
        cand_df = res.test_samples
    gate = promotion_gate(cand_df, prod_df)
    dataset = {"cutoff": now.isoformat(timespec="seconds"), "weeks": weeks, "n_positions": len(positions), "selection": sel,
               "hash": hashlib.sha1(pd.util.hash_pandas_object(data.seg_obs, index=False).values.tobytes()).hexdigest()[:16]}
    action = "kept"
    if prod_df is None:      # primeira versão: exige o critério de aceite (MAE >= 20% menor que o melhor baseline)
        if res.report["accept_eta"] and gate["ok"]:
            v = registry.register(res.bundle, res.report, dataset)
            registry.promote(v)
            action = "promoted"
        else:                # segue o melhor baseline, mantendo o aviso de estimativa
            v = registry.register(dataclasses.replace(res.bundle, eta=None, calibrator=None), res.report, dataset)
            registry.promote(v)
            action = "baseline_only"
    else:
        v = registry.register(res.bundle, res.report, dataset)
        if gate["ok"]:
            registry.promote(v)
            action = "promoted"
    with engine.begin() as conn:
        conn.execute(db.events.insert().values(ts=now, kind="retrain", detail=json.dumps(
            {"version": v, "action": action, "gate": gate["reasons"]})[:490]))
    log.info("retreino: %s -> %s", v, action)
    return {"version": v, "action": action, "gate": gate, "report": res.report, "previous": prod_version}


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    s = get_settings()
    from ..db import init_db, make_engine
    eng = make_engine(s.database_url)
    init_db(eng)
    out = run_retrain(eng, ModelRegistry(s.registry_dir), settings=s)
    print(json.dumps({k: out[k] for k in ("version", "action", "gate")}, indent=2, default=str))
