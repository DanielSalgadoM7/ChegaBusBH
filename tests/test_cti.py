# casos de teste de integração
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from chegabus import db
from chegabus.api.main import MSG_FALLBACK, create_app
from chegabus.gtfs import gtfs_version
from chegabus.ingestion.worker import IngestionWorker
from chegabus.jobs.sync_gtfs import sync_gtfs
from chegabus.ml.registry import ModelRegistry
from chegabus.monitor import compute_daily_metrics
from chegabus.simulator.pbh_server import ReplayServer

from .helpers import gtfs_data, new_env


def busy_stop(env):
    # parada com mais previsões em cache
    best = max((k for k in env.cache._kv if k.startswith("pred:")),
               key=lambda k: len(env.cache.get(k, now=env.clock.t.timestamp() * 0 + 1e12) or []), default=None)
    assert best, "nenhuma previsão em cache"
    return best.split(":", 1)[1]


def api(env, stop):
    r = env.client.get(f"/paradas/{stop}/previsoes")
    assert r.status_code == 200
    return r.json()


def test_cti01_periodic_ingestion(env):
    ts, rows = [], []
    for k in range(3):
        a, _ = env.cycle(k)
        assert a["ok"] and a["n_valid"] > 0
        ts.append(max(p["ts"] for p in env.cache.hgetall("positions").values()))
        with env.engine.connect() as c:
            rows.append(c.execute(text("select count(*) from positions")).scalar())
    assert ts[0] < ts[1] < ts[2] and rows[0] < rows[1] < rows[2]


def test_cti02_cycle_time_under_10s(env):
    d = []
    for k in range(25):
        t0 = time.perf_counter()
        env.cycle(k)
        d.append(time.perf_counter() - t0)
    assert np.percentile(d, 95) < 10.0


def test_cti03_invalid_gps_discarded(env, caplog):
    hdr = "EV;HR;LT;LG;NV;VL;NL;DG;SV;DT\n"
    f1 = hdr + "1;20261125080000;-19.920000;-43.940000;JUMP;10;X;0;1;0\n1;20261125080000;-19.921000;-43.941000;OK1;10;X;0;1;0\n"
    f2 = (hdr + "1;20261125080020;-19.875000;-43.940000;JUMP;10;X;0;1;0\n"          
           "1;20261125080020;-10.000000;-43.940000;OUT;10;X;0;1;0\n"                 
           "1;20261125080020;-19.922000;-43.942000;DUP;10;X;0;1;0\n"
           "1;20261125080020;-19.922000;-43.942000;DUP;10;X;0;1;0\n")             
    srv = ReplayServer([f1, f2])
    w = IngestionWorker(env.engine, env.cache, srv.fetch_text, {}, env.settings)
    with caplog.at_level(logging.INFO):
        w.run_cycle(env.times[0])
        w.run_cycle(env.times[1])
    pos = env.cache.hgetall("positions")
    assert "OUT" not in pos and pos["JUMP"]["lat"] == pytest.approx(-19.92)
    assert w.discard_counts == {"salto_impossivel": 1, "fora_de_bh": 1, "duplicado": 1}
    assert "descartadas" in caplog.text
    env.infer.run_cycle(env.times[1])
    for k in env.cache._kv:
        if k.startswith("pred:"):
            assert not any(p["vehicle_id"] in ("JUMP", "OUT", "DUP") for p in env.cache.get(k, now=0) or [])


def test_cti04_gtfs_sync(env, tmp_path, caplog):
    v0 = gtfs_version(env.engine)
    d = {k: (v.copy() if v is not None else None) for k, v in gtfs_data().items()}
    st = d["stop_times"]
    trip = st[st.trip_id.str.startswith("T5101_0_")].trip_id.iloc[0]
    last = st[st.trip_id == trip].sort_values("stop_sequence").iloc[-1]
    ref = d["stops"][d["stops"].stop_id == last.stop_id].iloc[0]
    d["stops"] = pd.concat([d["stops"], pd.DataFrame([{"stop_id": "PNEW", "stop_code": "PNEW", "stop_name": "AV NOVA 999",
                                                       "lat": ref.lat + 0.0004, "lon": ref.lon + 0.0004}])], ignore_index=True)
    d["stop_times"] = pd.concat([st, pd.DataFrame([{"trip_id": trip, "stop_sequence": int(last.stop_sequence) + 1,
                                                    "stop_id": "PNEW", "arrival_secs": int(last.arrival_secs) + 60}])],
                                ignore_index=True)
    from chegabus.gtfs import import_gtfs
    import_gtfs(env.engine, d)
    assert gtfs_version(env.engine) != v0
    assert any(p["stop_id"] == "PNEW" for p in env.client.get("/paradas", params={"q": "AV NOVA"}).json()["paradas"])
    v1 = gtfs_version(env.engine)
    with caplog.at_level(logging.ERROR):
        out = sync_gtfs(env.engine, b"arquivo corrompido")
    assert not out["ok"] and gtfs_version(env.engine) == v1 and "GTFS rejeitado" in caplog.text
    assert env.client.get("/paradas", params={"q": "AV NOVA"}).json()["paradas"]       


def test_cti05_offline_equals_online_inference(world, warm_env):
    import joblib
    b_offline = world["res"].bundle
    b_online, _ = world["registry"].load("production")
    df = pd.DataFrame({"route": ["5101", "9250"], "direction": [0, 1], "seg": [3, 5], "seg_len": [430.0, 450.0],
                       "band": [1, 3], "daytype": [0, 0], "recent_speed": [18.0, np.nan]})
    a, b = b_offline.predict_segments(df), b_online.predict_segments(df)
    assert np.abs(a[["q10", "q50", "q90"]].values - b[["q10", "q50", "q90"]].values).max() < 0.01
    for k in warm_env.cache._kv:
        if k.startswith("pred:"):
            for p in warm_env.cache.get(k, now=0):
                assert 0 <= p["p50"] <= 120


def test_cti06_passed_vehicle_not_listed_and_sorted(warm_env):
    env = warm_env
    pos = env.cache.hgetall("positions")
    checked = 0
    for k in list(env.cache._kv):
        if not k.startswith("pred:"):
            continue
        stop = k.split(":", 1)[1]
        for p in env.cache.get(k, now=0):
            pat = env.infer.patterns[(p["route"], p["direction"])]
            s, _ = pat.shape.project(np.array([pos[p["vehicle_id"]]["lat"]]), np.array([pos[p["vehicle_id"]]["lon"]]))
            assert pat.stop_dist[pat.stop_ids.index(stop)] > s[0] - 1
            checked += 1
    assert checked > 0
    items = [i["eta_min"] for i in api(env, busy_stop(env))["previsoes"]]
    assert items == sorted(items)


def test_cti07_one_load_class_per_vehicle(warm_env):
    seen = {}
    for k in list(warm_env.cache._kv):
        if k.startswith("pred:"):
            for p in warm_env.cache.get(k, now=0):
                seen.setdefault(p["vehicle_id"], set()).add(p["lotacao"])
    assert seen and all(len(v) == 1 and v <= {"Baixa", "Média", "Alta"} for v in seen.values())


def test_cti08_fallback_when_pbh_fails(warm_env):
    env = warm_env
    stop = busy_stop(env)
    assert api(env, stop)["modo"] == "tempo_real"
    env.server.mode = "503"
    env.clock.t = env.times[20] + timedelta(seconds=100)
    assert not env.ingest.run_cycle(env.clock.t)["ok"]
    r = api(env, stop)
    assert r["modo"] == "horario_programado" and r["mensagem"] == MSG_FALLBACK
    assert r["previsoes"] and all(not i["tempo_real"] for i in r["previsoes"])


def test_cti09_fallback_when_model_fails(tmp_path, live_frames):
    frames, times, _ = live_frames
    empty = ModelRegistry(str(tmp_path / "vazio"))
    env = new_env(tmp_path, empty, frames, times)
    for k in range(3):
        a, b = env.cycle(k)
        assert a["ok"] and not b["ok"]
    r = env.client.get("/paradas/P510105/previsoes")
    assert r.status_code == 200 and r.json()["modo"] == "horario_programado"
    import os
    v = empty.register(object(), {}, {})
    empty.promote(v)
    os.remove(os.path.join(empty.root, v, "model.joblib"))
    env.cycle(3)
    assert env.client.get("/paradas/P510105/previsoes").status_code == 200


def test_cti10_stale_vehicle_uses_schedule(warm_env):
    env = warm_env
    stop = busy_stop(env)
    env.clock.t = env.times[19] + timedelta(seconds=150)
    env.cache.set("ingest:last_ok", env.clock.t.timestamp() * 0 + pd.Timestamp(env.clock.t).value / 1e9)
    st = env.infer.run_cycle(env.clock.t)
    assert st["ok"] and st["vehicles"] == 0 and st["stale"] > 0
    r = api(env, stop)
    assert r["previsoes"] and all(not i["tempo_real"] and i["aviso"] == MSG_FALLBACK for i in r["previsoes"])


def test_cti11_latency_p95_under_2s_50_users(warm_env):
    env = warm_env
    stop = busy_stop(env)
    app = env.client.app

    def user(_):
        c, out = TestClient(app), []
        for _ in range(10):
            t0 = time.perf_counter()
            r = c.get(f"/paradas/{stop}/previsoes")
            out.append((time.perf_counter() - t0, r.status_code))
        return out

    with ThreadPoolExecutor(50) as ex:
        res = [x for chunk in ex.map(user, range(50)) for x in chunk]
    assert all(code == 200 for _, code in res)
    assert np.percentile([t for t, _ in res], 95) <= 2.0


def test_cti12_anonymous_feedback(env):
    pid = "V5101000:P510105:1"
    for ok in (True, False):
        r = env.client.post("/feedback", json={"prediction_id": pid, "linha": "5101", "correta": ok})
        assert r.status_code == 201
    cols = {c.name for c in db.feedback.columns}
    assert not cols & {"ip", "device_id", "lat", "lon", "location", "user_id"}
    with env.engine.connect() as c:
        rows = c.execute(text("select prediction_id, line, correct, created_at from feedback")).all()
    assert len(rows) == 2 and rows[0][0] == pid and rows[0][3] is not None
    assert env.client.post("/feedback", json={"prediction_id": pid, "linha": "5101", "correta": True,
                                              "ip": "1.2.3.4"}).status_code == 422


def test_cti14_service_isolation(warm_env):
    env = warm_env
    stop = busy_stop(env)
    env.clock.t = env.times[19] + timedelta(minutes=10)           
    assert env.client.get("/health").status_code == 200
    r = api(env, stop)
    assert r["modo"] == "horario_programado"


def test_cti15_geolocation_not_persisted(warm_env, caplog):
    env = warm_env
    lat, lon = -19.9190123, -43.9386456
    with caplog.at_level(logging.DEBUG):
        r = env.client.post("/paradas/proximas", json={"lat": lat, "lon": lon})
    assert r.status_code == 200 and r.json()["paradas"]
    dump = ""
    with env.engine.connect() as c:
        for t in db.metadata.sorted_tables:
            dump += " ".join(map(str, c.execute(text(f"select * from {t.name}")).all()))
    for needle in ("19.9190123", "43.9386456"):
        assert needle not in dump and needle not in caplog.text
        assert needle not in str(env.cache._kv) and needle not in str(env.cache._hash)


def test_monitoring_compares_predicted_vs_actual(env):
    env.run(len(env.times))
    out = compute_daily_metrics(env.engine, date(2026, 11, 25), env.settings)
    assert out["n_matched"] > 0 and np.isfinite(out["mae"]) and 0 <= out["coverage80"] <= 1
    with env.engine.connect() as c:
        assert c.execute(text("select count(*) from metrics where name='mae'")).scalar() >= 1
