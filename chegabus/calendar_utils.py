# faixa horária e tipo de dia
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

BANDS = ["madrugada", "pico_manha", "entrepico", "pico_tarde", "noite"]
DAYTYPES = ["util", "sabado", "domingo", "feriado"]

# feriados 2026
HOLIDAYS_2026 = {
    "2026-01-01", "2026-02-16", "2026-02-17", "2026-04-03", "2026-04-21", "2026-05-01",
    "2026-06-04", "2026-08-15", "2026-09-07", "2026-10-12", "2026-11-02", "2026-11-15",
    "2026-11-20", "2026-12-08", "2026-12-25",
}
_HOL = pd.to_datetime(sorted(HOLIDAYS_2026))


def time_band_arr(idx: pd.DatetimeIndex) -> np.ndarray:
    h = np.asarray(idx.hour)
    return np.select([h < 6, h < 9, h < 16, h < 20], [0, 1, 2, 3], default=4).astype(int)


def day_type_arr(idx: pd.DatetimeIndex) -> np.ndarray:
    dow = np.asarray(idx.dayofweek)
    out = np.where(dow == 5, 1, np.where(dow == 6, 2, 0))
    out = np.where(np.isin(idx.normalize(), _HOL), 3, out)
    return out.astype(int)


def band_and_daytype(epoch_s: float) -> tuple[int, int]:
    idx = pd.DatetimeIndex([pd.to_datetime(epoch_s, unit="s")])
    return int(time_band_arr(idx)[0]), int(day_type_arr(idx)[0])


def to_epoch(ts) -> float:
    return pd.Timestamp(ts).value / 1e9


def from_epoch(t: float) -> dt.datetime:
    return pd.to_datetime(t, unit="s").to_pydatetime()


def series_epoch(s: pd.Series) -> np.ndarray:
    return ((pd.to_datetime(s) - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(float)
