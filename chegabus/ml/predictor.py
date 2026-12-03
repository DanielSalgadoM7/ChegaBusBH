# inferência de ETA
from __future__ import annotations

import numpy as np
import pandas as pd

from ..calendar_utils import band_and_daytype
from ..config import Settings, get_settings


def predict_cumulative(bundle, patterns: dict, speed_index, veh: pd.DataFrame, mode: str = "model",
                       settings: Settings | None = None) -> pd.DataFrame:
    """Cada previsão é por segmento (calculada uma vez por combinação de atributos) e somada até a parada;
    a incerteza combina os segmentos como soma em quadratura (calibrada depois no nível do ETA)."""
    cfg = settings or get_settings()
    rows, rs_cache = [], {}
    for r in veh.itertuples():
        pat = patterns.get((str(r.route), int(r.direction)))
        if pat is None:
            continue
        n = pat.n_stops
        s = max(float(r.s), float(pat.stop_dist[0]))
        if s >= pat.stop_dist[-1]:
            continue
        k = int(np.clip(np.searchsorted(pat.stop_dist, s, side="right") - 1, 0, n - 2))
        band, dtp = band_and_daytype(r.t)
        for j in range(k, n - 1):
            w = (pat.stop_dist[j + 1] - s) / pat.seg_len[j] if j == k else 1.0
            key = (pat.number, pat.direction, j, int(r.t // 60))
            if key not in rs_cache:
                rs_cache[key] = bundle_speed(speed_index, pat, j, r.t)
            rows.append((r.i, pat.number, pat.direction, pat.regional, j, float(pat.seg_len[j]), band, dtp,
                         rs_cache[key], w, float(pat.sched_seg_s[j])))
    cols = ["i", "route", "direction", "regional", "seg", "seg_len", "band", "daytype", "recent_speed", "w", "sched"]
    d = pd.DataFrame(rows, columns=cols)
    if d.empty:
        return pd.DataFrame(columns=["i", "target_seq", "p10", "p50", "p90", "low_conf", "sched_min", "regional"])
    sp = bundle.predict_segments(d, mode=mode)
    p50 = sp.q50.to_numpy() * d.w.to_numpy()
    lo = np.maximum(sp.q50 - sp.q10, 0).to_numpy() * d.w.to_numpy()
    hi = np.maximum(sp.q90 - sp.q50, 0).to_numpy() * d.w.to_numpy()
    d["p50"], d["lo2"], d["hi2"] = p50, lo ** 2, hi ** 2
    d["sched"] = d.sched * d.w
    d["nobs"] = sp.n_obs.to_numpy()
    g = d.groupby("i", sort=False)
    d["cp50"], d["clo2"], d["chi2"] = g.p50.cumsum(), g.lo2.cumsum(), g.hi2.cumsum()
    d["csched"], d["cnobs"] = g.sched.cumsum(), g.nobs.cummin()
    first_rs = g.recent_speed.transform("first")
    d["target_seq"] = d.seg + 1
    out = d[["i", "target_seq", "regional"]].copy()
    m50 = d.cp50.to_numpy() / 60
    lo_v, hi_v = m50 - np.sqrt(d.clo2) / 60, m50 + np.sqrt(d.chi2) / 60
    if bundle.calibrator is not None and mode == "model":
        lo_v, hi_v = bundle.calibrator.apply(lo_v, hi_v, d.regional.to_numpy())
    atypical = (first_rs < 3).to_numpy() | (d.cp50 > 3 * d.csched).to_numpy()
    low = (d.cnobs < cfg.min_obs_confidence).to_numpy() | atypical
    w_ = cfg.low_conf_widen
    lo_v = np.where(low, m50 - (m50 - lo_v) * w_, lo_v)  
    hi_v = np.where(low, m50 + (hi_v - m50) * w_, hi_v)
    out["p50"], out["p10"], out["p90"] = m50, np.maximum(lo_v, 0), hi_v
    out["low_conf"], out["sched_min"] = low, d.csched.to_numpy() / 60
    return out[out.p50 <= cfg.max_eta_min].reset_index(drop=True)


def bundle_speed(speed_index, pat, seg, t):
    return speed_index.get(pat.number, pat.direction, seg, t) if speed_index is not None else float("nan")


def speed_eta_min(patterns, veh: pd.DataFrame, bundle) -> pd.DataFrame:
    out = []
    for r in veh.itertuples():
        pat = patterns.get((str(r.route), int(r.direction)))
        if pat is None:
            continue
        v = bundle.baseline.line_speed_mps.get(str(r.route), bundle.baseline.global_speed)
        for k, dk in enumerate(pat.stop_dist):
            if dk > r.s:
                out.append((r.i, k, (dk - r.s) / v / 60))
    return pd.DataFrame(out, columns=["i", "target_seq", "b2"])


def schedule_eta_min(patterns, veh: pd.DataFrame) -> pd.DataFrame:
    out = []
    for r in veh.itertuples():
        pat = patterns.get((str(r.route), int(r.direction)))
        if pat is None:
            continue
        cum_t = np.concatenate([[0.0], np.cumsum(pat.sched_seg_s)])
        for k, dk in enumerate(pat.stop_dist):
            if dk > r.s:
                frac = np.interp(r.s, pat.stop_dist, cum_t)
                out.append((r.i, k, (cum_t[k] - frac) / 60))
    return pd.DataFrame(out, columns=["i", "target_seq", "b1"])
