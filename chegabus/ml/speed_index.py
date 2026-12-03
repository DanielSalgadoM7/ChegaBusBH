# cálculo da velocidade mediana recente por segmento
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict

import numpy as np
import pandas as pd


class RecentSpeedIndex:
    def __init__(self, window_s: int = 900):
        self.window = window_s
        self._d: dict[tuple, tuple[list, list]] = defaultdict(lambda: ([], []))

    def add(self, route, direction, seg, t: float, speed_kmh: float):
        if speed_kmh and speed_kmh > 0:
            ts, sp = self._d[(str(route), int(direction), int(seg))]
            ts.append(t)
            sp.append(float(speed_kmh))

    def bulk_load(self, df: pd.DataFrame):
        for key, g in df.sort_values("t").groupby(["route", "direction", "seg"]):
            self._d[(str(key[0]), int(key[1]), int(key[2]))] = (g.t.tolist(), g.speed_kmh.tolist())

    def get(self, route, direction, seg, t: float) -> float:
        item = self._d.get((str(route), int(direction), int(seg)))
        if not item:
            return float("nan")
        ts, sp = item
        lo, hi = bisect_left(ts, t - self.window), bisect_left(ts, t)
        return float(np.median(sp[lo:hi])) if hi > lo else float("nan")

    def prune(self, now: float):
        for key, (ts, sp) in list(self._d.items()):
            cut = bisect_left(ts, now - 2 * self.window)
            if cut:
                del ts[:cut], sp[:cut]
