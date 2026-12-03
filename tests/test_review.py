# testes de front end, loaders, backtesting, robustez, pontualidade, GRU, frota de pico
import os
import time
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from chegabus import db
from chegabus.ingestion.loaders import LoadError, load_boarding, load_survey
from chegabus.ingestion.worker import IngestionWorker
from chegabus.jobs.retrain import run_retrain
from chegabus.ml.coverage import day_coverage, filter_data
from chegabus.ml.gru_benchmark import gru_should_replace
from chegabus.ml.registry import ModelRegistry
from chegabus.ml.train import walk_forward
from chegabus.monitor import compute_punctuality
from chegabus.simulator.pbh_server import ReplayServer, frame_to_csv

from .helpers import LINE_MAP, new_env

STATIC = os.path.join(os.path.dirname(__file__), "..", "chegabus", "api", "static")

def test_frontend_served_and_light(env):
    r = env.client.get("/")
    assert r.status_code == 200 and "ChegaBus" in r.text
    total = sum(os.path.getsize(os.path.join(STATIC, f)) for f in os.listdir(STATIC))
    assert total < 2 * 1024 * 1024    
    for f in ("app.js", "style.css", "manifest.webmanifest", "sw.js"):
        assert env.client.get("/" + f).status_code == 200
    assert env.client.get("/paradas?q=P510105").status_code == 200  


def test_frontend_requirements_present_in_source():
    html = open(os.path.join(STATIC, "index.html"), encoding="utf-8").read()
    js = open(os.path.join(STATIC, "app.js"), encoding="utf-8").read()
    css = open(os.path.join(STATIC, "style.css"), encoding="utf-8").read()
    assert 'name="viewport"' in html and "Estimativa por IA" in html and "Sem Tempo Real" in html
    assert "min-height:44px" in css and "min-width:44px" in css                                    
    assert "Permissão negada" in js and "disabled = true" in js and "setInterval(refresh, 20000)" in js
    assert "Lotação baixa" in js and "▁" in js                                                      
    assert "login" not in html.lower().replace("sem login", "")                                      

def test_loaders(tmp_path, env):
    b = "linha;parada;tipo_dia;embarque\n5101;P510101;Útil;120,5\n5101;P510101;Sábado;60\n9250;P925001;Domingo;30\n"
    assert load_boarding(env.engine, b) == 3
    s = ("linha,sentido,hora,tipo_dia,max_passageiros,fator_rotatividade\n"
         "5101,0,7,util,55,1.4\n5101,1,18,sabado,40,1.2\n")
    assert load_survey(env.engine, s) == 2
    with env.engine.connect() as c:
        assert c.execute(db.boarding.select()).all()[0].boardings == 120.5
    with pytest.raises(LoadError):
        load_boarding(env.engine, "a;b\n1;2\n")

def test_coverage_filter_and_pilot(world):
    cov = day_coverage(world["data"], world["engine"])
    assert cov.coverage.between(0, 1).all() and len(cov)
    kept, summ = filter_data(world["data"], world["engine"], min_coverage=0.0, pilot_lines=["5101"])
    assert set(kept.tracks.route) == {"5101"} and summ["window_days"] >= 13
    none, s2 = filter_data(world["data"], world["engine"], min_coverage=0.8)   # base sintética tem cobertura baixa
    assert s2["trips_after"] == 0


def test_retrain_rejects_short_window(world, tmp_path):
    with pytest.raises(ValueError, match="janela"):
        run_retrain(world["engine"], ModelRegistry(str(tmp_path)), now=datetime(2026, 11, 16), weeks=3,
                    min_coverage=0.0, min_window_days=21, test_days=3, val_days=3)


def test_walk_forward_backtest(world):
    folds = walk_forward(world["data"], world["patterns"], world["idx"], n_folds=2, test_days=2, val_days=2, n_estimators=60)
    assert len(folds) == 2 and folds[0]["fold_end"] < folds[1]["fold_end"]
    assert all(np.isfinite(f["mae_model"]) and 0.5 < f["coverage80"] < 0.95 for f in folds)
    assert folds[1]["mae_model"] < folds[1]["mae_b3"] * 1.15  


def test_report_has_horizons_and_missing_data_robustness(world):
    r = world["res"].report
    assert {"0-5", "5-10", "10-20"} <= set(r["by_horizon"]["model"])
    assert r["robustness"]["missing_speed"] <= r["eta"]["model"]["mae"] * 1.30


def test_line_punctuality_endpoint(world, env):
    out = compute_punctuality(world["engine"], date(2026, 11, 3))
    assert out and all(0 <= v["pontuais_pct"] <= 100 for v in out.values())
    from sqlalchemy import insert
    with env.engine.begin() as c:
        c.execute(insert(db.metrics), [dict(day="2026-11-03", name="pontualidade", scope="linha:5101", value=80.0)])
    r = env.client.get("/linhas/5101/pontualidade").json()
    assert r["media_pct"] == 80.0 and env.client.get("/linhas/0000/pontualidade").json()["media_pct"] is None


def test_gru_replacement_criteria():
    ok = gru_should_replace(1.0, 0.9, 0.80, 0.80, {"A": 1.0}, {"A": 0.9}, 2.0)
    assert ok["replace"]
    for kw, why in ((dict(mae_gru=0.97), "MAE"), (dict(cycle_s=6.0), "ciclo"), (dict(regional_gru={"A": 1.2}), "regional")):
        args = dict(mae_lgbm=1.0, mae_gru=0.9, cov_lgbm=0.8, cov_gru=0.8, regional_lgbm={"A": 1.0},
                    regional_gru={"A": 0.9}, cycle_s=2.0)
        args.update(kw)
        r = gru_should_replace(**args)
        assert not r["replace"] and any(why in x for x in r["reasons"])


def test_peak_fleet_cycle_under_10s(tmp_path, world, live_frames):
    frames, times, df = live_frames
    base = df[df.bucket == df.bucket.min()].copy()
    big = pd.concat([base.assign(vehicle_id=base.vehicle_id + f"_{i}") for i in range(400)])
    env = new_env(tmp_path, world["registry"], [frame_to_csv(big)] * 3, times)
    durs = []
    for k in range(3):
        t0 = time.perf_counter()
        a = env.ingest.run_cycle(times[k])
        b = env.infer.run_cycle(times[k])
        durs.append(time.perf_counter() - t0)
        assert a["ok"] and b["ok"]
    print("veículos:", len(big), "ciclos (s):", [round(d, 2) for d in durs])
    assert max(durs) < 10.0
