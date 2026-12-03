# avaliação no nível do ETA: amostras, métricas, fatias, robustez
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .predictor import predict_cumulative, schedule_eta_min, speed_eta_min

HORIZONS = [(0, 5), (5, 10), (10, 20)]


def build_eta_samples(data, patterns, t_min: float, t_max: float, step: int = 5, max_targets: int = 6,
                      max_h_min: float = 20.0) -> pd.DataFrame:
    if data.tracks.empty:
        return pd.DataFrame()
    first_t = data.tracks.groupby("trip_id").t.min()
    trips = first_t[(first_t >= t_min) & (first_t < t_max)].index
    pas = data.passages[data.passages.trip_id.isin(trips)]
    pas_by_trip = {k: dict(zip(g.seq, g.t)) for k, g in pas.groupby("trip_id")}
    rows, sid = [], 0
    for tid, g in data.tracks[data.tracks.trip_id.isin(trips)].groupby("trip_id", sort=False):
        pm = pas_by_trip.get(tid)
        if not pm:
            continue
        pat = patterns[(g.route.iat[0], int(g.direction.iat[0]))]
        for t, s in zip(g.t.values[::step], g.s.values[::step]):
            ahead = [(k, tk) for k, tk in sorted(pm.items()) if pat.stop_dist[k] > s][:max_targets]
            for k, tk in ahead:
                y = (tk - t) / 60
                if 0 < y <= max_h_min:
                    rows.append((sid, tid, g.route.iat[0], int(g.direction.iat[0]), pat.regional, t, s, k, y))
            sid += 1
    return pd.DataFrame(rows, columns=["i", "trip_id", "route", "direction", "regional", "t", "s", "target_seq", "y"])


def score_samples(bundle, patterns, speed_index, samples: pd.DataFrame, mode="model") -> pd.DataFrame:
    veh = samples.drop_duplicates("i")[["i", "route", "direction", "t", "s"]]
    cum = predict_cumulative(bundle, patterns, speed_index, veh, mode=mode)
    df = samples.merge(cum[["i", "target_seq", "p10", "p50", "p90", "low_conf"]], on=["i", "target_seq"], how="inner")
    df = df.merge(schedule_eta_min(patterns, veh), on=["i", "target_seq"], how="left")
    df = df.merge(speed_eta_min(patterns, veh, bundle), on=["i", "target_seq"], how="left")
    return df


def horizon_label(y) -> pd.Series:
    return pd.cut(y, [0, 5, 10, 20, 1e9], labels=["0-5", "5-10", "10-20", ">20"], right=True)


def eta_metrics(df: pd.DataFrame, col="p50") -> dict:
    e = df[col] - df.y
    out = {"n": int(len(df)), "mae": float(e.abs().mean()), "median_ae": float(e.abs().median()),
           "rmse": float(np.sqrt((e ** 2).mean())), "mape": float((e.abs() / df.y).mean()),
           "within_2min": float((e.abs() <= 2).mean())}
    mask = df.y <= 10
    out["mae_0_10"] = float(e[mask].abs().mean()) if mask.any() else float("nan")
    return out


def interval_metrics(df: pd.DataFrame) -> dict:
    cover = ((df.y >= df.p10) & (df.y <= df.p90)).mean()
    pin = lambda q, p: np.maximum(q * (df.y - p), (q - 1) * (df.y - p)).mean()  # noqa: E731
    return {"coverage80": float(cover), "pinball": float((pin(0.1, df.p10) + pin(0.5, df.p50) + pin(0.9, df.p90)) / 3)}


def slice_report(df: pd.DataFrame, col="p50") -> pd.DataFrame:
    d = df.copy()
    d["abs_err"] = (d[col] - d.y).abs()
    d["horizon"] = horizon_label(d.y)
    from ..calendar_utils import day_type_arr, time_band_arr
    idx = pd.DatetimeIndex(pd.to_datetime(d.t, unit="s"))
    d["band"], d["daytype"] = time_band_arr(idx), day_type_arr(idx)
    rows = []
    for dim in ("regional", "route", "horizon", "band", "daytype"):
        for k, g in d.groupby(dim, observed=True):
            rows.append({"dim": dim, "value": str(k), "n": len(g), "mae": g.abs_err.mean()})
    r = pd.DataFrame(rows)
    mean = d.abs_err.mean()
    r["flag_gt_1_5x"] = r.mae > 1.5 * mean       # fatia a investigar antes da aceitação
    return r


def regional_mae(df: pd.DataFrame, col="p50") -> dict:
    return (df.assign(e=(df[col] - df.y).abs()).groupby("regional").e.mean()).to_dict()


def degrade(samples: pd.DataFrame, kind: str, patterns=None, seed=0) -> pd.DataFrame:
    d = samples.copy()
    rng = np.random.default_rng(seed)
    if kind == "noise30":
        d["s"] = d.s + rng.normal(0, 30, len(d))
    elif kind == "delay90":
        d["t"] = d.t - 90                   # posição vista 90 s depois: ETA verdadeiro era menor
        d["y"] = d.y                        # referência mantida; o erro mede o efeito do atraso
        d["s"] = d.s - 5.0 * 90             # aprox. 5 m/s * 90 s
    return d


def sanity_checks(df: pd.DataFrame, max_min=120.0, tol_min=0.75, max_violation_rate=0.02) -> dict:
    # nenhuma previsão negativa ou > 120 min; o ETA do mesmo veículo deve diminuir ao se aproximar
    ok_range = bool(((df.p50 >= 0) & (df.p50 <= max_min)).all())
    bad = tot = 0
    for _, g in df.sort_values("t").groupby(["trip_id", "target_seq"]):
        if len(g) > 2:
            tot += 1
            bad += int((np.diff(g.p50.values) > tol_min).mean() > 0.2)
    rate = bad / tot if tot else 0.0
    return {"range_ok": ok_range, "monotonic_violation_rate": rate, "monotonic_ok": rate <= max_violation_rate}


def load_metrics(y_true, y_pred) -> dict:
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
            "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
            "alta_como_baixa": float(((np.asarray(y_true) == 2) & (np.asarray(y_pred) == 0)).sum()
                                     / max(1, (np.asarray(y_true) == 2).sum()))}


def horizon_metrics(df: pd.DataFrame, col="p50") -> dict:
    h = horizon_label(df.y)
    return {str(k): eta_metrics(g, col) for k, g in df.groupby(h, observed=True)}
