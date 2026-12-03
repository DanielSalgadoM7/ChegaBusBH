# treinamento e avaliação: baselines, LightGBM quantílico, classificador de lotação, calibração
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import Settings, get_settings
from . import evaluation as ev
from .models import (LOAD_FEATURES, ConformalCalibrator, MedianBaseline, ModelBundle, QuantileETA,
                     RouteEncoder)
from .speed_index import RecentSpeedIndex


@dataclass
class TrainResult:
    bundle: ModelBundle
    report: dict
    test_samples: pd.DataFrame = field(default_factory=pd.DataFrame)
    splits: dict = field(default_factory=dict)


def with_recent_speed(obs: pd.DataFrame, idx: RecentSpeedIndex) -> pd.DataFrame:
    obs = obs.copy()
    obs["recent_speed"] = [idx.get(r, d, s, t) for r, d, s, t in
                           zip(obs.route, obs.direction, obs.seg, obs.t_start)]
    return obs


def temporal_split(obs: pd.DataFrame, test_days: float, val_days: float):
    t_max = obs.t_start.max()
    t_test0 = t_max - test_days * 86400
    t_val0 = t_test0 - val_days * 86400
    return (obs[obs.t_start < t_val0], obs[(obs.t_start >= t_val0) & (obs.t_start < t_test0)],
            obs[obs.t_start >= t_test0], (t_val0, t_test0, t_max + 1))


def train_load_classifier(bundle: ModelBundle, survey: pd.DataFrame, boarding: pd.DataFrame, seed=42) -> dict:
    import lightgbm as lgb
    from ..calendar_utils import time_band_arr
    s = survey.copy()
    s["band"] = time_band_arr(pd.DatetimeIndex(pd.to_datetime(s.hour.astype(int), unit="h")))
    t1, t2 = np.quantile(s.max_load, [1 / 3, 2 / 3])
    s["label"] = np.where(s.max_load <= t1, 0, np.where(s.max_load <= t2, 1, 2))
    bm = boarding.groupby(["route", "daytype"]).boardings.mean() if len(boarding) else pd.Series(dtype=float)
    tn = s.groupby(["route", "band"]).turnover.mean()
    lookup = {(str(r), int(d)): float(v) for (r, d), v in bm.items()}
    lookup.update({("turn", str(r), int(b)): float(v) for (r, b), v in tn.items()})
    bundle.load_lookup = lookup
    bundle.load_global = (float(bm.mean()) if len(bm) else 0.0, float(s.turnover.mean()))
    bundle.load_thresholds = (float(t1), float(t2))
    X = bundle.load_frame(s.route, s.direction, s.band, s.daytype)
    tr, te = train_test_split(np.arange(len(s)), test_size=0.25, random_state=seed, stratify=s.label)
    clf = lgb.LGBMClassifier(objective="multiclass", n_estimators=200, learning_rate=0.05, num_leaves=15,
                             random_state=seed, verbosity=-1, n_jobs=2)
    clf.fit(X.iloc[tr], s.label.iloc[tr], categorical_feature=["route_c"])
    bundle.load_clf = clf
    pred = clf.predict(X.iloc[te])
    base_cls = s.iloc[tr].groupby(["route", "band"]).label.agg(lambda x: x.mode().iat[0])
    base_pred = [base_cls.get((r, b), 1) for r, b in zip(s.route.iloc[te], s.band.iloc[te])]
    return {"model": ev.load_metrics(s.label.iloc[te], pred),
            "baseline": ev.load_metrics(s.label.iloc[te], base_pred), "thresholds": [float(t1), float(t2)]}


def train_bundle(data, patterns, speed_index: RecentSpeedIndex, survey: pd.DataFrame | None = None,
                 boarding: pd.DataFrame | None = None, settings: Settings | None = None,
                 test_days: float = 7, val_days: float = 7, step: int = 5, n_estimators: int = 300) -> TrainResult:
    cfg = settings or get_settings()
    obs = data.seg_obs
    if len(obs) < 200:
        raise ValueError("dados insuficientes para treinar (<200 segmentos observados)")
    tr, va, te, (t_val0, t_test0, t_end) = temporal_split(obs, test_days, val_days)
    if len(tr) < 100 or len(va) < 50:
        raise ValueError("janela de dados curta demais para a divisão temporal treino/validação/teste")
    enc = RouteEncoder().fit(obs.route)
    base = MedianBaseline().fit(tr)
    bundle = ModelBundle(enc, base, min_obs=cfg.min_obs_confidence)
    tr_f, va_f = with_recent_speed(tr, speed_index), with_recent_speed(va, speed_index)
    Xtr, _, _ = bundle.feature_frame(tr_f)
    Xva, hist_va, _ = bundle.feature_frame(va_f)
    bundle.eta = QuantileETA(n_estimators=n_estimators).fit(Xtr, tr.seconds.values, Xva, va.seconds.values)
    ratio = va.seconds.values / np.maximum(hist_va, 1.0)
    bundle.spread = (float(np.quantile(ratio, 0.1)), float(np.quantile(ratio, 0.9)))

    val_s = ev.build_eta_samples(data, patterns, t_val0, t_test0, step=step)
    val_sc = ev.score_samples(bundle, patterns, speed_index, val_s)
    bundle.calibrator = ConformalCalibrator(0.8).fit(val_sc.p10, val_sc.p90, val_sc.y, val_sc.regional)

    test_s = ev.build_eta_samples(data, patterns, t_test0, t_end, step=step)
    if test_s.empty:
        raise ValueError("sem amostras de teste")
    sc = ev.score_samples(bundle, patterns, speed_index, test_s)
    b3 = ev.score_samples(bundle, patterns, speed_index, test_s, mode="baseline")[["i", "target_seq", "p50"]]
    sc = sc.merge(b3.rename(columns={"p50": "b3"}), on=["i", "target_seq"], how="left").dropna(subset=["b1", "b2", "b3"])
    m = {k: ev.eta_metrics(sc, k) for k in ("p50", "b1", "b2", "b3")}
    best_base = min(m[k]["mae"] for k in ("b1", "b2", "b3"))
    improvement = 1 - m["p50"]["mae"] / best_base
    report = {
        "n_train": len(tr), "n_val": len(va), "n_test_samples": len(sc),
        "eta": {"model": m["p50"], "b1_gtfs": m["b1"], "b2_dist_vel": m["b2"], "b3_mediana": m["b3"]},
        "by_horizon": {"model": ev.horizon_metrics(sc, "p50"), "b3_mediana": ev.horizon_metrics(sc, "b3")},
        "interval": ev.interval_metrics(sc),
        "regional_mae": ev.regional_mae(sc),
        "improvement_vs_best_baseline": improvement,
        "accept_eta": bool(improvement >= 0.20 and m["p50"]["mae_0_10"] <= 2.5),
        "sanity": ev.sanity_checks(sc),
        "slices_flagged": ev.slice_report(sc).query("flag_gt_1_5x").to_dict("records"),
        "robustness": {k: ev.eta_metrics(ev.score_samples(bundle, patterns, speed_index, ev.degrade(test_s, k)))["mae"]
                       for k in ("noise30", "delay90")},
    }
    report["robustness"]["missing_speed"] = ev.eta_metrics(ev.score_samples(bundle, patterns, None, test_s))["mae"]
    if survey is not None and len(survey) >= 60:
        report["load"] = train_load_classifier(bundle, survey, boarding if boarding is not None else pd.DataFrame())
    bundle.meta = {"t_val0": t_val0, "t_test0": t_test0, "baseline_mae": best_base}
    return TrainResult(bundle, report, sc, {"t_val0": t_val0, "t_test0": t_test0})


def truncate(data, t_end: float):
    from .segments import TripData
    first = data.tracks.groupby("trip_id").t.min()
    ids = set(first[first < t_end].index)
    return TripData(data.seg_obs[data.seg_obs.trip_id.isin(ids)], data.tracks[data.tracks.trip_id.isin(ids)],
                    data.passages[data.passages.trip_id.isin(ids)], data.speed_obs[data.speed_obs.t < t_end])


def walk_forward(data, patterns, speed_index, n_folds: int = 2, test_days: float = 3, val_days: float = 3,
                 n_estimators: int = 100, **kw) -> list[dict]:
    t_max = data.seg_obs.t_start.max() + 1
    out = []
    for f in range(n_folds, 0, -1):
        cut = t_max - (f - 1) * test_days * 86400
        res = train_bundle(truncate(data, cut), patterns, speed_index, None, None, test_days=test_days,
                           val_days=val_days, n_estimators=n_estimators, **kw)
        m = res.report["eta"]
        out.append({"fold_end": cut, "mae_model": m["model"]["mae"], "mae_b3": m["b3_mediana"]["mae"],
                    "coverage80": res.report["interval"]["coverage80"]})
    return out
