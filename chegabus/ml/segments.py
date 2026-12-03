# preparação de dados: map-matching, detecção de passagem em paradas e tempo por segmento.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..calendar_utils import day_type_arr, series_epoch, time_band_arr
from ..config import Settings, get_settings


@dataclass
class TripData:
    seg_obs: pd.DataFrame     # trip_id, route, direction, seg, t_start, seconds, seg_len, band, daytype
    tracks: pd.DataFrame      # trip_id, route, direction, t, s, speed
    passages: pd.DataFrame    # trip_id, route, direction, seq, t
    speed_obs: pd.DataFrame   # route, direction, seg, t, speed_kmh


def _empty() -> TripData:
    return TripData(
        pd.DataFrame(columns=["trip_id", "route", "direction", "seg", "t_start", "seconds", "seg_len", "band", "daytype"]),
        pd.DataFrame(columns=["trip_id", "route", "direction", "t", "s", "speed"]),
        pd.DataFrame(columns=["trip_id", "route", "direction", "seq", "t"]),
        pd.DataFrame(columns=["route", "direction", "seg", "t", "speed_kmh"]))


def build_trips(positions: pd.DataFrame, patterns: dict, settings: Settings | None = None,
                gap_s: float = 600, max_read_gap_s: float = 120) -> TripData:
    """positions: ts, vehicle_id, line_number, direction, lat, lon, speed."""
    cfg = settings or get_settings()
    if positions.empty:
        return _empty()
    pos = positions.copy()
    pos["ts"] = pd.to_datetime(pos["ts"])
    pos["t"] = series_epoch(pos["ts"])
    pos = pos.sort_values(["vehicle_id", "line_number", "direction", "t"])
    tracks, passages, segs, speeds = [], [], [], []
    trip_n = 0
    for (veh, line, direction), g in pos.groupby(["vehicle_id", "line_number", "direction"], sort=False):
        pat = patterns.get((str(line), int(direction)))
        if pat is None:
            continue
        brk = (g.t.diff() > gap_s).cumsum()
        for _, c in g.groupby(brk):
            if len(c) < 5:
                continue
            s, off = pat.shape.project(c.lat.values, c.lon.values)
            keep = off <= cfg.max_off_route_m         
            c, s = c[keep], s[keep]
            if len(c) < 5:
                continue
            s = np.maximum.accumulate(s)
            if s[-1] - s[0] < 500:                  
                continue
            t = c.t.values
            trip_n += 1
            tid = f"{veh}|{line}|{direction}|{int(t[0])}"
            tracks.append(pd.DataFrame({"trip_id": tid, "route": str(line), "direction": int(direction),
                                        "t": t, "s": s, "speed": c.speed.values}))
            # passagem por cada parada: primeiro instante a <= raio da parada
            seq_t = {}
            for k, dk in enumerate(pat.stop_dist):
                thr = dk - cfg.stop_radius_m
                i = int(np.searchsorted(s, thr, side="left"))
                if i <= 0 or i >= len(s) or t[i] - t[i - 1] > max_read_gap_s:
                    continue
                ds = s[i] - s[i - 1]
                f = (thr - s[i - 1]) / ds if ds > 0 else 0.0
                seq_t[k] = t[i - 1] + f * (t[i] - t[i - 1])
            for k, tk in seq_t.items():
                passages.append((tid, str(line), int(direction), k, tk))
            for k in sorted(seq_t):
                if k + 1 in seq_t:
                    sec = seq_t[k + 1] - seq_t[k]
                    L = float(pat.seg_len[k])
                    if sec >= 5 and L / sec * 3.6 <= cfg.max_speed_kmh:
                        segs.append((tid, str(line), int(direction), k, seq_t[k], sec, L))
            seg_idx = np.clip(np.searchsorted(pat.stop_dist, s, side="right") - 1, 0, pat.n_stops - 2)
            mv = c.speed.values > 0
            if mv.any():
                speeds.append(pd.DataFrame({"route": str(line), "direction": int(direction), "seg": seg_idx[mv],
                                            "t": t[mv], "speed_kmh": c.speed.values[mv]}))
    if not tracks:
        return _empty()
    seg_obs = pd.DataFrame(segs, columns=["trip_id", "route", "direction", "seg", "t_start", "seconds", "seg_len"])
    if len(seg_obs):
        dti = pd.DatetimeIndex(pd.to_datetime(seg_obs.t_start, unit="s"))
        seg_obs["band"], seg_obs["daytype"] = time_band_arr(dti), day_type_arr(dti)
    else:
        seg_obs["band"], seg_obs["daytype"] = [], []
    return TripData(seg_obs, pd.concat(tracks, ignore_index=True),
                    pd.DataFrame(passages, columns=["trip_id", "route", "direction", "seq", "t"]),
                    pd.concat(speeds, ignore_index=True) if speeds else _empty().speed_obs)
