# critérios de seleção de dados (Plano de Testes 2.1): cobertura de GPS >= 80% das viagens programadas por dia, janela mínima de 3 semanas e conjunto piloto de linha
from __future__ import annotations

import pandas as pd
from sqlalchemy import text

from ..calendar_utils import to_epoch
from .segments import TripData, _empty

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def scheduled_trips(engine) -> pd.DataFrame:
    # viagens programadas por (linha, sentido, dia da semana)
    t = pd.read_sql(text("""SELECT r.route_number AS route, t.direction_id AS direction, t.service_id AS sid, COUNT(*) AS n
                            FROM gtfs_trips t JOIN gtfs_routes r ON r.route_id=t.route_id GROUP BY 1,2,3"""), engine)
    cal = pd.read_sql(text("SELECT * FROM gtfs_calendar"), engine)
    rows = []
    for _, r in t.iterrows():
        days = [i for i, d in enumerate(WEEKDAYS) if cal.empty or int(cal.loc[cal.service_id == r.sid, d].iloc[0] if (cal.service_id == r.sid).any() else 1)]
        rows += [(r.route, int(r.direction), d, int(r.n)) for d in (days if days else range(7))]
    return pd.DataFrame(rows, columns=["route", "direction", "dow", "n"]).groupby(["route", "direction", "dow"], as_index=False).n.sum()


def day_coverage(data: TripData, engine) -> pd.DataFrame:
    if data.tracks.empty:
        return pd.DataFrame(columns=["route", "direction", "day", "coverage"])
    first = data.tracks.groupby(["trip_id", "route", "direction"]).t.min().reset_index()
    first["day"] = pd.to_datetime(first.t, unit="s").dt.normalize()
    obs = first.groupby(["route", "direction", "day"]).size().rename("obs").reset_index()
    obs["dow"] = obs.day.dt.dayofweek
    sch = scheduled_trips(engine)
    m = obs.merge(sch, on=["route", "direction", "dow"], how="left")
    m["coverage"] = (m.obs / m.n.where(m.n > 0)).fillna(0).clip(upper=1.0)
    return m[["route", "direction", "day", "coverage"]]


def filter_data(data: TripData, engine, min_coverage: float = 0.8, pilot_lines=None) -> tuple[TripData, dict]:
    cov = day_coverage(data, engine)
    keep = data.tracks.groupby("trip_id").agg(route=("route", "first"), direction=("direction", "first"), t=("t", "min")).reset_index()
    keep["day"] = pd.to_datetime(keep.t, unit="s").dt.normalize()
    keep = keep.merge(cov, on=["route", "direction", "day"], how="left").fillna({"coverage": 0.0})
    ok = keep.coverage >= min_coverage
    if pilot_lines:
        ok &= keep.route.isin([str(x) for x in pilot_lines])
    ids = set(keep.loc[ok, "trip_id"])
    days = keep.loc[ok, "day"]
    summary = {"trips_before": len(keep), "trips_after": int(ok.sum()),
               "window_days": float((days.max() - days.min()).days + 1) if len(days) else 0.0}
    if not ids:
        return _empty(), summary
    tr = data.tracks[data.tracks.trip_id.isin(ids)]
    keys = set(zip(tr.route, tr.direction))
    so = data.speed_obs[[(r, d) in keys for r, d in zip(data.speed_obs.route, data.speed_obs.direction)]]
    return TripData(data.seg_obs[data.seg_obs.trip_id.isin(ids)], tr, data.passages[data.passages.trip_id.isin(ids)], so), summary
