# Gerador de dados sintéticos (GTFS + GPS + embarque/sobe-desce) para desenvolvimento e testes.
# Ele não vai substituir os dados reais da BHTRANS: serve para exercitar o pipeline ponta a ponta
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from ..calendar_utils import day_type_arr, time_band_arr
from ..geo import Polyline

ROUTES = [("5101", "CENTRO", -19.9190, -43.9386, 0.0), ("9250", "NORTE", -19.8400, -43.9300, 1.1),
          ("3032", "BARREIRO", -19.9700, -44.0200, 2.2)]
BAND_SPEED = {0: 1.15, 1: 0.70, 2: 1.0, 3: 0.68, 4: 0.95}       
DAY_SPEED = {0: 1.0, 1: 1.1, 2: 1.2, 3: 1.2}
N_STOPS = 14


def _route_geometry(lat0, lon0, phase):
    n = 120
    th = np.linspace(0, 1, n)
    lat = lat0 + th * 0.045 * np.cos(phase) + 0.004 * np.sin(6 * th + phase)
    lon = lon0 + th * 0.045 * np.sin(phase + 0.7) + 0.004 * np.cos(5 * th + phase)
    poly = Polyline(lat, lon)
    stop_s = np.linspace(40, poly.length - 40, N_STOPS)
    return poly, stop_s


def build_gtfs(routes=ROUTES, headway_min=20, first_h=5, last_h=22):
    stops, rts, trips, stimes, shapes, rows = [], [], [], [], [], {}
    stop_lat_names = {}
    for ridx, (num, regional, lat0, lon0, ph) in enumerate(routes):
        poly, stop_s = _route_geometry(lat0, lon0, ph)
        rid = f"R{num}"
        rts.append({"route_id": rid, "route_short_name": num})
        for d in (0, 1):
            sid = f"S{num}_{d}"
            p = poly if d == 0 else Polyline(poly.lat[::-1], poly.lon[::-1])
            shapes += [{"shape_id": sid, "shape_pt_sequence": i, "shape_pt_lat": la, "shape_pt_lon": lo}
                       for i, (la, lo) in enumerate(zip(p.lat, p.lon))]
            ss = stop_s if d == 0 else (poly.length - stop_s)[::-1]
            slat, slon = p.point_at(ss)
            ids = [f"P{num}{k:02d}" if d == 0 else f"P{num}{N_STOPS - 1 - k:02d}" for k in range(N_STOPS)]
            for k, (i_, la, lo) in enumerate(zip(ids, slat, slon)):
                if i_ not in stop_lat_names:
                    stop_lat_names[i_] = 1
                    stops.append({"stop_id": i_, "stop_code": i_, "stop_name": f"AV EXEMPLO {num} {i_[-2:]}",
                                  "stop_lat": la, "stop_lon": lo})
            nominal = np.concatenate([[0], np.cumsum(np.diff(ss) / (18 / 3.6))])
            for h in range(first_h, last_h):
                for m in range(0, 60, headway_min):
                    tid = f"T{num}_{d}_{h:02d}{m:02d}"
                    trips.append({"route_id": rid, "service_id": "WK", "trip_id": tid, "direction_id": d, "shape_id": sid})
                    t0 = h * 3600 + m * 60
                    for k in range(N_STOPS):
                        a = int(t0 + nominal[k])
                        stimes.append({"trip_id": tid, "arrival_time": f"{a // 3600:02d}:{a % 3600 // 60:02d}:{a % 60:02d}",
                                       "stop_id": ids[k], "stop_sequence": k + 1})
    cal = pd.DataFrame([{"service_id": "WK", **{d: 1 for d in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")}}])
    return {"stops.txt": pd.DataFrame(stops), "routes.txt": pd.DataFrame(rts), "trips.txt": pd.DataFrame(trips),
            "stop_times.txt": pd.DataFrame(stimes), "shapes.txt": pd.DataFrame(shapes), "calendar.txt": cal}


def write_gtfs_dir(path: str, files: dict):
    import os
    os.makedirs(path, exist_ok=True)
    for name, df in files.items():
        df.to_csv(os.path.join(path, name), index=False)


def simulate_positions(start: datetime, n_days: int, routes=ROUTES, trips_per_day=18, seed=0, dt=20) -> pd.DataFrame:
    # GPS a cada 20 s com a velocidade dependendo de linha, trecho, faixa horária, tipo de dia e ruído
    rng = np.random.default_rng(seed)
    out = []
    for ridx, (num, regional, lat0, lon0, ph) in enumerate(routes):
        poly, stop_s = _route_geometry(lat0, lon0, ph)
        seg_factor = rng.uniform(0.75, 1.25, N_STOPS - 1)
        reg_factor = {"CENTRO": 0.85, "NORTE": 1.0, "BARREIRO": 1.15}.get(regional, 1.0)
        for day in range(n_days):
            d0 = datetime(start.year, start.month, start.day) + timedelta(days=day)
            dtype = int(day_type_arr(pd.DatetimeIndex([d0]))[0])
            for d in (0, 1):
                p = poly if d == 0 else Polyline(poly.lat[::-1], poly.lon[::-1])
                ss = stop_s if d == 0 else (poly.length - stop_s)[::-1]
                sf = seg_factor if d == 0 else seg_factor[::-1]
                starts = np.sort(rng.uniform(5.5, 22, trips_per_day) * 3600)
                for ti, t0 in enumerate(starts):
                    band = int(time_band_arr(pd.DatetimeIndex([d0 + timedelta(seconds=float(t0))]))[0])
                    s, t, k, dwell = 0.0, float(t0), 0, 0.0
                    ts_l, s_l, v_l = [], [], []
                    while s < p.length - 5 and len(ts_l) < 500:
                        seg = int(np.clip(np.searchsorted(ss, s, side="right") - 1, 0, N_STOPS - 2))
                        v = 5.0 * BAND_SPEED[band] * DAY_SPEED[dtype] * reg_factor * sf[seg] * rng.lognormal(0, 0.12)
                        if dwell > 0:
                            v_now, dwell = 0.0, dwell - dt
                        else:
                            v_now = v
                        ts_l.append(t); s_l.append(s); v_l.append(v_now * 3.6)
                        s += v_now * dt
                        t += dt
                        while k < N_STOPS and s >= ss[k]:
                            dwell = max(dwell, rng.uniform(10, 40) * (1.5 if band in (1, 3) else 1.0))
                            k += 1
                    s_arr = np.array(s_l)
                    la, lo = p.point_at(s_arr)
                    la = la + rng.normal(0, 4e-5, len(la))
                    lo = lo + rng.normal(0, 4e-5, len(lo))
                    out.append(pd.DataFrame({
                        "ts": [d0 + timedelta(seconds=float(x)) for x in ts_l],
                        "vehicle_id": f"V{num}{d}{ti:02d}", "line_code": f"C{num}", "line_number": num,
                        "direction": d, "lat": la, "lon": lo, "speed": v_l}))
    return pd.concat(out, ignore_index=True)


def simulate_survey_boarding(routes=ROUTES, seed=0):
    rng = np.random.default_rng(seed)
    sv, bd = [], []
    for num, regional, *_ in routes:
        base = {"CENTRO": 55, "NORTE": 40, "BARREIRO": 30}.get(regional, 35)
        for d in (0, 1):
            for dtp in (0, 1, 2):
                for hour in range(5, 23):
                    band = int(time_band_arr(pd.DatetimeIndex([datetime(2026, 1, 5, hour)]))[0])
                    peak = 1.6 if band in (1, 3) else 1.0
                    for _ in range(4):
                        load = max(3, rng.normal(base * peak * (0.6 if dtp else 1.0), 6))
                        sv.append({"route": num, "direction": d, "hour": hour, "daytype": dtp,
                                   "max_load": load, "turnover": 1.2 + 0.3 * peak + rng.normal(0, 0.05)})
        for k in range(N_STOPS):
            for dtp in (0, 1, 2):
                bd.append({"route": num, "stop_id": f"P{num}{k:02d}", "daytype": dtp,
                           "boardings": base * rng.uniform(0.5, 1.5) * (0.6 if dtp else 1)})
    return pd.DataFrame(sv), pd.DataFrame(bd)


def seed_database(engine, start=datetime(2026, 11, 2), n_days=14, routes=ROUTES, trips_per_day=18, seed=0):
    # popula GTFS, histórico de GPS, sobe/desce e embarque
    from sqlalchemy import insert
    from .. import db
    from ..gtfs import import_gtfs, parse_gtfs
    import tempfile
    db.init_db(engine)
    with tempfile.TemporaryDirectory() as tmp:
        write_gtfs_dir(tmp, build_gtfs(routes))
        import_gtfs(engine, parse_gtfs(tmp))
    pos = simulate_positions(start, n_days, routes, trips_per_day, seed)
    with engine.begin() as conn:
        for i in range(0, len(pos), 20000):
            conn.execute(insert(db.positions), db.records(pos.iloc[i:i + 20000]))
    sv, bd = simulate_survey_boarding(routes, seed)
    sv.to_sql("survey", engine, if_exists="append", index=False)
    bd.to_sql("boarding", engine, if_exists="append", index=False)
    return pos
