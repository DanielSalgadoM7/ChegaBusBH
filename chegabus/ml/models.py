# baselines, LightGBM quantílico (ETA), classificador de lotação, calibração conformal e ModelBundle
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

QUANTILES = (0.1, 0.5, 0.9)
FEATURES = ["route_c", "direction", "seg", "seg_len", "band", "daytype", "recent_speed", "hist_median"]
LOAD_FEATURES = ["route_c", "direction", "band", "daytype", "boarding_mean", "turnover"]
LOAD_LABELS = ["Baixa", "Média", "Alta"]


class MedianBaseline:
    # mediana histórica por segmento × faixa × tipo de dia, com encolhimento hierárquico
    K = 5.0
    LEVELS = {"l3": ["route", "direction", "seg"], "l2": ["route", "direction", "seg", "band"],
              "l1": ["route", "direction", "seg", "band", "daytype"]}

    def fit(self, obs: pd.DataFrame) -> "MedianBaseline":
        self.global_speed = float((obs.seg_len / obs.seconds).median())
        self.tables = {n: obs.groupby(c).seconds.agg(["median", "count"]).reset_index()
                       .rename(columns={"median": "m", "count": "n"}) for n, c in self.LEVELS.items()}
        sp = obs.assign(v=obs.seg_len / obs.seconds).groupby("route").v.mean()
        self.line_speed_mps = sp.to_dict()
        return self

    def predict(self, df: pd.DataFrame):
        d = df[["route", "direction", "seg", "seg_len", "band", "daytype"]].reset_index(drop=True)
        pred = (d.seg_len / self.global_speed).to_numpy(float)
        n3 = np.zeros(len(d))
        for name in ("l3", "l2", "l1"):
            cols = self.LEVELS[name]
            m = d[cols].merge(self.tables[name], on=cols, how="left")
            n = m["n"].fillna(0).to_numpy(float)
            med = np.nan_to_num(m["m"].to_numpy(float))
            pred = np.where(n > 0, (n * med + self.K * pred) / (n + self.K), pred)
            if name == "l3":
                n3 = n
        return pred, n3


class RouteEncoder:
    def fit(self, routes):
        self.vocab = {r: i for i, r in enumerate(sorted(set(map(str, routes))))}
        return self

    def transform(self, routes) -> np.ndarray:
        return np.array([self.vocab.get(str(r), -1) for r in routes])


class QuantileETA:
    def __init__(self, n_estimators=300, learning_rate=0.05, seed=42):
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=31,
                           min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
                           random_state=seed, verbosity=-1, n_jobs=2)

    def fit(self, X, y, Xv=None, yv=None):
        self.models = {}
        for q in QUANTILES:
            m = lgb.LGBMRegressor(objective="quantile", alpha=q, **self.params)
            kw = {}
            if Xv is not None and len(Xv):
                kw = dict(eval_set=[(Xv, yv)], eval_metric="quantile",
                          callbacks=[lgb.early_stopping(30, verbose=False)])
            m.fit(X, y, categorical_feature=["route_c"], **kw)
            self.models[q] = m
        return self

    def predict(self, X) -> np.ndarray:
        q = np.column_stack([self.models[a].predict(X) for a in QUANTILES])
        return np.maximum(np.sort(q, axis=1), 1.0)   # sem cruzamento de quantis, mínimo 1 s


class ConformalCalibrator:

    def __init__(self, level=0.8):
        self.level, self.qhat, self.default = level, {}, 0.0

    @staticmethod
    def _q(scores, level):
        n = len(scores)
        if n == 0:
            return 0.0
        return float(np.quantile(scores, min(1.0, np.ceil((n + 1) * level) / n)))

    def fit(self, lo, hi, y, groups):
        lo, hi, y, groups = map(np.asarray, (lo, hi, y, groups))
        score = np.maximum(lo - y, y - hi)
        self.default = self._q(score, self.level)
        for g in np.unique(groups):
            idx = groups == g
            self.qhat[g] = self._q(score[idx], self.level) if idx.sum() >= 30 else self.default
        return self

    def apply(self, lo, hi, groups):
        q = np.array([self.qhat.get(g, self.default) for g in groups])
        return np.maximum(lo - q, 0.0), hi + q


@dataclass
class ModelBundle:
    encoder: RouteEncoder
    baseline: MedianBaseline
    eta: QuantileETA | None = None                     # None => serve o baseline (aviso mantido)
    spread: tuple = (0.7, 1.5)                         # razões P10/P50 e P90/P50 do baseline
    calibrator: ConformalCalibrator | None = None
    load_clf: object | None = None
    load_thresholds: tuple = (0.0, 0.0)
    load_lookup: dict = field(default_factory=dict)    # (route, daytype) -> boarding_mean ; ("turn", route, band)
    load_global: tuple = (0.0, 0.0)
    min_obs: int = 30
    meta: dict = field(default_factory=dict)

    # --- ETA por segmento -------------------------------------------------
    def feature_frame(self, df: pd.DataFrame):
        hist, n_obs = self.baseline.predict(df)
        X = pd.DataFrame({
            "route_c": self.encoder.transform(df.route).astype(int), "direction": df.direction.to_numpy(int),
            "seg": df.seg.to_numpy(int), "seg_len": df.seg_len.to_numpy(float), "band": df.band.to_numpy(int),
            "daytype": df.daytype.to_numpy(int), "recent_speed": df.recent_speed.to_numpy(float),
            "hist_median": hist})
        return X[FEATURES], hist, n_obs

    def predict_segments(self, df: pd.DataFrame, mode="model") -> pd.DataFrame:
        X, hist, n_obs = self.feature_frame(df)
        if self.eta is None or mode == "baseline":
            q = np.column_stack([hist * self.spread[0], hist, hist * self.spread[1]])
        else:
            q = self.eta.predict(X)
        return pd.DataFrame({"q10": q[:, 0], "q50": q[:, 1], "q90": q[:, 2], "hist": hist, "n_obs": n_obs})

    # --- lotação -----------------------------------------------------------
    def load_frame(self, route, direction, band, daytype) -> pd.DataFrame:
        bm = [self.load_lookup.get((str(r), int(d)), self.load_global[0]) for r, d in zip(route, daytype)]
        tn = [self.load_lookup.get(("turn", str(r), int(b)), self.load_global[1]) for r, b in zip(route, band)]
        return pd.DataFrame({"route_c": self.encoder.transform(route).astype(int),
                             "direction": np.asarray(direction, int), "band": np.asarray(band, int),
                             "daytype": np.asarray(daytype, int), "boarding_mean": bm, "turnover": tn})[LOAD_FEATURES]

    def predict_load(self, route, direction, band, daytype) -> list[str]:
        if self.load_clf is None:
            return ["Média"] * len(route)
        cls = self.load_clf.predict(self.load_frame(route, direction, band, daytype))
        return [LOAD_LABELS[int(c)] for c in cls]
