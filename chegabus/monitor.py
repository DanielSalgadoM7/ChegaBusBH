# monitoramento previsto x realizado (MAE, cobertura), feedback, deriva (PSI/KS) e gatilhos de retreino."""
from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import delete, insert, select, text

from . import db
from .config import get_settings
from .gtfs import load_patterns, load_regionais
from .ml.segments import build_trips


def psi(ref, cur, bins: int = 10) -> float:
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, edges)[0] / len(ref)
    b = np.histogram(cur, edges)[0] / len(cur)
    a, b = np.clip(a, 1e-6, None), np.clip(b, 1e-6, None)
    return float(((b - a) * np.log(b / a)).sum())


def ks_stat(ref, cur) -> float:
    from scipy.stats import ks_2samp
    return float(ks_2samp(ref, cur).statistic)


def compute_daily_metrics(engine, day: date, settings=None, persist=True) -> dict:
    cfg = settings or get_settings()
    d0, d1 = datetime(day.year, day.month, day.day), datetime(day.year, day.month, day.day) + timedelta(days=1)
    preds = pd.read_sql(select(db.predictions_log).where(db.predictions_log.c.issued_ts >= d0,
                                                          db.predictions_log.c.issued_ts < d1), engine)
    out: dict = {"n_predictions": len(preds)}
    if preds.empty:
        return out
    patterns = load_patterns(engine, load_regionais(cfg.regionais_csv))
    pos = pd.read_sql(select(db.positions).where(db.positions.c.ts >= d0 - timedelta(hours=1),
                                                  db.positions.c.ts < d1 + timedelta(hours=1)), engine)
    data = build_trips(pos, patterns, cfg)
    pas = data.passages.assign(vehicle_id=data.passages.trip_id.str.split("|").str[0])
    preds["issued_e"] = ((pd.to_datetime(preds.issued_ts) - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1))
    m = preds.merge(pas, left_on=["vehicle_id", "route", "direction", "target_seq"],
                    right_on=["vehicle_id", "route", "direction", "seq"], how="inner")
    m = m[m.t >= m.issued_e - 30].sort_values("t").drop_duplicates("id")
    if m.empty:
        return out
    m["actual_min"] = (m.t - m.issued_e) / 60
    m["err"] = (m.eta_p50 - m.actual_min).abs()
    m["cover"] = ((m.actual_min >= m.eta_p10) & (m.actual_min <= m.eta_p90)).astype(float)
    m["regional"] = [patterns[(r, int(dr))].regional if (r, int(dr)) in patterns else "GLOBAL"
                     for r, dr in zip(m.route, m.direction)]
    out.update(n_matched=len(m), mae=float(m.err.mean()), coverage80=float(m.cover.mean()))
    out["by_regional"] = {k: {"mae": float(g.err.mean()), "coverage80": float(g.cover.mean())} for k, g in m.groupby("regional")}
    fb = pd.read_sql(select(db.feedback).where(db.feedback.c.created_at >= d0, db.feedback.c.created_at < d1), engine)
    out["feedback_negative_rate"] = float((fb.correct == 0).mean()) if len(fb) else None
    if persist:
        rows = [(day.isoformat(), "mae", "GLOBAL", out["mae"]), (day.isoformat(), "coverage80", "GLOBAL", out["coverage80"])]
        rows += [(day.isoformat(), "mae", k, v["mae"]) for k, v in out["by_regional"].items()]
        rows += [(day.isoformat(), "coverage80", k, v["coverage80"]) for k, v in out["by_regional"].items()]
        if out["feedback_negative_rate"] is not None:
            rows.append((day.isoformat(), "feedback_negative_rate", "GLOBAL", out["feedback_negative_rate"]))
        with engine.begin() as conn:
            conn.execute(delete(db.metrics).where(db.metrics.c.day == day.isoformat()))
            conn.execute(insert(db.metrics), [dict(day=a, name=b, scope=c, value=v) for a, b, c, v in rows])
    return out


def _metric(engine, day: date, name: str, scope="GLOBAL"):
    with engine.connect() as c:
        r = c.execute(text("SELECT value FROM metrics WHERE day=:d AND name=:n AND scope=:s"),
                      {"d": day.isoformat(), "n": name, "s": scope}).first()
    return None if r is None else r[0]


def check_alerts(engine, day: date, rise: float = 0.30, cycle_budget_s: float = 10.0) -> list[str]:
    alerts = []
    for name in ("mae", "feedback_negative_rate"):
        cur, prev = _metric(engine, day, name), _metric(engine, day - timedelta(days=7), name)
        if cur is not None and prev and cur > prev * (1 + rise):
            alerts.append(f"{name} subiu {cur / prev - 1:.0%} na semana")
    cs = pd.read_sql(select(db.cycle_stats.c.duration_s).where(
        db.cycle_stats.c.ts >= datetime(day.year, day.month, day.day),
        db.cycle_stats.c.ts < datetime(day.year, day.month, day.day) + timedelta(days=1)), engine)
    if len(cs) and cs.duration_s.quantile(0.95) > cycle_budget_s:
        alerts.append("ciclo de ingestão p95 acima de 10 s")
    return alerts


def retrain_triggers(engine, day: date, ref_seconds_per_m=None, cur_seconds_per_m=None) -> list[str]:
    trig = [a for a in check_alerts(engine, day) if a.startswith("mae")]
    with engine.connect() as c:
        n = c.execute(text("SELECT COUNT(*) FROM events WHERE kind='itinerary_changed' AND ts >= :t"),
                      {"t": datetime(day.year, day.month, day.day) - timedelta(days=7)}).scalar()
    if n:
        trig.append("mudança de itinerário detectada no GTFS")
    if ref_seconds_per_m is not None and cur_seconds_per_m is not None and len(cur_seconds_per_m) > 100:
        if psi(ref_seconds_per_m, cur_seconds_per_m) > 0.25 or ks_stat(ref_seconds_per_m, cur_seconds_per_m) > 0.2:
            trig.append("deriva sazonal de tempos por segmento (PSI/KS)")
    return trig


def compute_punctuality(engine, day: date, settings=None, tolerance: float = 0.20, persist=True) -> dict:
    cfg = settings or get_settings()
    d0, d1 = datetime(day.year, day.month, day.day), datetime(day.year, day.month, day.day) + timedelta(days=1)
    patterns = load_patterns(engine, load_regionais(cfg.regionais_csv))
    pos = pd.read_sql(select(db.positions).where(db.positions.c.ts >= d0, db.positions.c.ts < d1), engine)
    data = build_trips(pos, patterns, cfg)
    res: dict = {}
    for tid, g in data.passages.groupby("trip_id"):
        r, dr = g.route.iat[0], int(g.direction.iat[0])
        pat = patterns.get((r, dr))
        if pat is None or len(g) < 3:
            continue
        g = g.sort_values("seq")
        a, b = int(g.seq.iat[0]), int(g.seq.iat[-1])
        sched = pat.sched_seg_s[a:b].sum()
        obs = g.t.iat[-1] - g.t.iat[0]
        res.setdefault(r, []).append(abs(obs - sched) <= tolerance * sched)
    out = {r: {"viagens": len(v), "pontuais_pct": 100.0 * sum(v) / len(v)} for r, v in res.items()}
    if persist and out:
        with engine.begin() as conn:
            conn.execute(delete(db.metrics).where(db.metrics.c.day == day.isoformat(), db.metrics.c.name == "pontualidade"))
            conn.execute(insert(db.metrics), [dict(day=day.isoformat(), name="pontualidade", scope=f"linha:{r}",
                                                   value=v["pontuais_pct"]) for r, v in out.items()])
    return out
