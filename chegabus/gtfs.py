# GTFS: leitura/validação, importação transacional e padrões de rota e horário programado
from __future__ import annotations

import hashlib
import io
import os
import zipfile
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
from sqlalchemy import delete, insert, select, text

from . import db
from .geo import Polyline

REQUIRED = {
    "stops.txt": ["stop_id", "stop_name", "stop_lat", "stop_lon"],
    "routes.txt": ["route_id", "route_short_name"],
    "trips.txt": ["route_id", "service_id", "trip_id"],
    "stop_times.txt": ["trip_id", "arrival_time", "stop_id", "stop_sequence"],
    "shapes.txt": ["shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"],
}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


class GTFSError(Exception):
    pass


def hms_to_secs(v) -> int | None:
    try:
        h, m, s = str(v).strip().split(":")
        return int(h) * 3600 + int(m) * 60 + int(s)
    except Exception:
        return None


def parse_gtfs(source) -> dict[str, pd.DataFrame]:
    files: dict[str, pd.DataFrame] = {}
    try:
        if isinstance(source, (bytes, bytearray)):
            zf = zipfile.ZipFile(io.BytesIO(source))
            read = lambda n: zf.open(n)
            names = set(zf.namelist())
        elif os.path.isdir(source):
            names = set(os.listdir(source))
            read = lambda n: open(os.path.join(source, n), "rb")
        else:
            zf = zipfile.ZipFile(source)
            read = lambda n: zf.open(n)
            names = set(zf.namelist())
        for name in list(REQUIRED) + ["calendar.txt"]:
            if name not in names:
                if name in REQUIRED:
                    raise GTFSError(f"arquivo obrigatório ausente: {name}")
                continue
            with read(name) as fh:
                files[name] = pd.read_csv(fh, dtype=str, encoding="utf-8-sig").fillna("")
    except GTFSError:
        raise
    except Exception as exc:
        raise GTFSError(f"GTFS inválido: {exc}") from exc

    for name, cols in REQUIRED.items():
        df = files[name]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise GTFSError(f"{name}: colunas ausentes {missing}")
        if df.empty:
            raise GTFSError(f"{name}: vazio")

    stops = files["stops.txt"].rename(columns={"stop_lat": "lat", "stop_lon": "lon"})
    stops["lat"] = pd.to_numeric(stops["lat"], errors="coerce")
    stops["lon"] = pd.to_numeric(stops["lon"], errors="coerce")
    if stops[["lat", "lon"]].isna().any().any():
        raise GTFSError("stops.txt: coordenadas inválidas")
    if "stop_code" not in stops.columns:
        stops["stop_code"] = stops["stop_id"]
    routes = files["routes.txt"].rename(columns={"route_short_name": "route_number"})[["route_id", "route_number"]]
    trips = files["trips.txt"].copy()
    trips["direction_id"] = pd.to_numeric(trips.get("direction_id", 0), errors="coerce").fillna(0).astype(int)
    if "shape_id" not in trips.columns:
        raise GTFSError("trips.txt: shape_id ausente")
    st = files["stop_times.txt"].copy()
    st["arrival_secs"] = st["arrival_time"].map(hms_to_secs)
    st["stop_sequence"] = pd.to_numeric(st["stop_sequence"], errors="coerce")
    if st[["arrival_secs", "stop_sequence"]].isna().any().any():
        raise GTFSError("stop_times.txt: horários/sequências inválidos")
    st["stop_sequence"] = st["stop_sequence"].astype(int)
    sh = files["shapes.txt"].rename(columns={"shape_pt_lat": "lat", "shape_pt_lon": "lon",
                                              "shape_pt_sequence": "seq"})
    for c in ("lat", "lon", "seq"):
        sh[c] = pd.to_numeric(sh[c], errors="coerce")
    if sh[["lat", "lon", "seq"]].isna().any().any():
        raise GTFSError("shapes.txt: valores inválidos")
    sh["seq"] = sh["seq"].astype(int)
    # integridade referencial
    if not set(st["stop_id"]) <= set(stops["stop_id"]):
        raise GTFSError("stop_times referencia parada inexistente")
    if not set(st["trip_id"]) <= set(trips["trip_id"]):
        raise GTFSError("stop_times referencia viagem inexistente")
    if not set(trips["shape_id"]) <= set(sh["shape_id"]):
        raise GTFSError("trips referencia shape inexistente")
    if not set(trips["route_id"]) <= set(routes["route_id"]):
        raise GTFSError("trips referencia rota inexistente")
    cal = files.get("calendar.txt")
    if cal is not None:
        cal = cal[["service_id"] + WEEKDAYS].copy()
        for d in WEEKDAYS:
            cal[d] = pd.to_numeric(cal[d], errors="coerce").fillna(0).astype(int)
    return {
        "stops": stops[["stop_id", "stop_code", "stop_name", "lat", "lon"]],
        "routes": routes,
        "trips": trips[["trip_id", "route_id", "service_id", "direction_id", "shape_id"]],
        "stop_times": st[["trip_id", "stop_sequence", "stop_id", "arrival_secs"]],
        "shapes": sh[["shape_id", "seq", "lat", "lon"]],
        "calendar": cal,
    }


def _representative_trips(data) -> pd.DataFrame:
    n = data["stop_times"].groupby("trip_id").size().rename("n")
    t = data["trips"].merge(n, left_on="trip_id", right_index=True)
    t = t.sort_values(["route_id", "direction_id", "n", "trip_id"], ascending=[True, True, False, True])
    return t.drop_duplicates(["route_id", "direction_id"])


def pattern_hashes(data) -> dict[tuple[str, int], str]:
    out = {}
    for _, tr in _representative_trips(data).iterrows():
        stops = data["stop_times"][data["stop_times"].trip_id == tr.trip_id].sort_values("stop_sequence")
        shp = data["shapes"][data["shapes"].shape_id == tr.shape_id].sort_values("seq")
        h = hashlib.sha1()
        h.update(",".join(stops.stop_id).encode())
        h.update(shp[["lat", "lon"]].round(6).to_csv(index=False).encode())
        out[(tr.route_id, int(tr.direction_id))] = h.hexdigest()
    return out


def import_gtfs(engine, data: dict, now: datetime | None = None) -> list[tuple[str, int]]:
    now = now or datetime.now()
    new_hash = pattern_hashes(data)
    changed: list[tuple[str, int]] = []
    with engine.begin() as conn:
        old = {(r.route_id, r.direction_id): r.hash for r in conn.execute(select(db.gtfs_pattern_hash))}
        if old:
            changed = [k for k, h in new_hash.items() if k in old and old[k] != h]
        for t in (db.gtfs_stop_times, db.gtfs_trips, db.gtfs_routes, db.gtfs_stops, db.gtfs_shapes,
                  db.gtfs_calendar, db.gtfs_pattern_hash):
            conn.execute(delete(t))
        for name, tbl, df in (("stops", "gtfs_stops", data["stops"]), ("routes", "gtfs_routes", data["routes"]),
                              ("trips", "gtfs_trips", data["trips"]),
                              ("stop_times", "gtfs_stop_times", data["stop_times"]),
                              ("shapes", "gtfs_shapes", data["shapes"])):
            df.to_sql(tbl, conn, if_exists="append", index=False, chunksize=5000)
        if data.get("calendar") is not None:
            data["calendar"].to_sql("gtfs_calendar", conn, if_exists="append", index=False)
        conn.execute(insert(db.gtfs_pattern_hash), [
            {"route_id": k[0], "direction_id": k[1], "hash": h} for k, h in new_hash.items()])
        version = hashlib.sha1("".join(sorted(new_hash.values())).encode()
                               + str(len(data["stops"])).encode()).hexdigest()[:12]
        conn.execute(delete(db.gtfs_meta))
        conn.execute(insert(db.gtfs_meta).values(version=version, imported_at=now))
        for k in changed:
            conn.execute(insert(db.events).values(ts=now, kind="itinerary_changed", detail=f"{k[0]}:{k[1]}"))
    return changed


def gtfs_version(engine) -> str | None:
    with engine.connect() as c:
        r = c.execute(select(db.gtfs_meta.c.version)).first()
    return r[0] if r else None


@dataclass
class RoutePattern:
    route_id: str
    number: str
    direction: int
    regional: str
    shape: Polyline
    stop_ids: list
    stop_names: list
    stop_lat: np.ndarray
    stop_lon: np.ndarray
    stop_dist: np.ndarray
    sched_seg_s: np.ndarray 

    @property
    def n_stops(self) -> int:
        return len(self.stop_ids)

    @property
    def seg_len(self) -> np.ndarray:
        return np.diff(self.stop_dist)

    @property
    def key(self):
        return (self.number, self.direction)


def load_regionais(path: str) -> dict[str, str]:
    if path and os.path.exists(path):
        df = pd.read_csv(path, dtype=str)
        return dict(zip(df["linha"], df["regional"]))
    return {}


def load_patterns(engine, regionais: dict | None = None) -> dict[tuple[str, int], RoutePattern]:
    regionais = regionais or {}
    rd = lambda t: pd.read_sql(select(t), engine)  # noqa: E731
    data = {"stops": rd(db.gtfs_stops), "routes": rd(db.gtfs_routes), "trips": rd(db.gtfs_trips),
            "stop_times": rd(db.gtfs_stop_times), "shapes": rd(db.gtfs_shapes)}
    if data["trips"].empty:
        return {}
    data["trips"] = data["trips"].rename(columns={"direction_id": "direction_id"})
    stops = data["stops"].set_index("stop_id")
    num = data["routes"].set_index("route_id")["route_number"]
    out = {}
    for _, tr in _representative_trips(data).iterrows():
        st = data["stop_times"][data["stop_times"].trip_id == tr.trip_id].sort_values("stop_sequence")
        shp = data["shapes"][data["shapes"].shape_id == tr.shape_id].sort_values("seq")
        poly = Polyline(shp.lat.values, shp.lon.values)
        sdf = stops.loc[st.stop_id]
        d, _ = poly.project(sdf.lat.values, sdf.lon.values)
        d = np.maximum.accumulate(d)
        for i in range(1, len(d)):
            d[i] = max(d[i], d[i - 1] + 1.0)
        sched = np.clip(np.diff(st.arrival_secs.values.astype(float)), 1.0, None)
        number = str(num[tr.route_id])
        out[(number, int(tr.direction_id))] = RoutePattern(
            route_id=tr.route_id, number=number, direction=int(tr.direction_id),
            regional=regionais.get(number, "GLOBAL"), shape=poly, stop_ids=list(st.stop_id),
            stop_names=list(sdf.stop_name), stop_lat=sdf.lat.values, stop_lon=sdf.lon.values,
            stop_dist=d, sched_seg_s=sched)
    return out


def scheduled_arrivals(engine, stop_id: str, now: datetime, per_line: int = 2) -> list[dict]:
    sql = text("""
        SELECT r.route_number AS route, t.direction_id AS direction, st.arrival_secs AS secs, t.service_id AS sid
        FROM gtfs_stop_times st JOIN gtfs_trips t ON t.trip_id = st.trip_id
        JOIN gtfs_routes r ON r.route_id = t.route_id WHERE st.stop_id = :sid""")
    df = pd.read_sql(sql, engine, params={"sid": stop_id})
    if df.empty:
        return []
    with engine.connect() as c:
        cal = pd.read_sql(select(db.gtfs_calendar), c)
    if not cal.empty:
        dayname = WEEKDAYS[now.weekday()]
        ok = set(cal.loc[cal[dayname] == 1, "service_id"])
        df = df[df.sid.isin(ok)]
    now_s = now.hour * 3600 + now.minute * 60 + now.second
    df = df[df.secs >= now_s].sort_values("secs")
    out = []
    for (_, _), g in df.groupby(["route", "direction"], sort=False):
        for _, r in g.head(per_line).iterrows():
            out.append({"route": r.route, "direction": int(r.direction), "eta_min": (r.secs - now_s) / 60.0})
    return sorted(out, key=lambda x: x["eta_min"])
