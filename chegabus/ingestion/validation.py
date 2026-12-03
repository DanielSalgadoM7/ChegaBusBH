"""Validação de leituras GPS: fora de BH, timestamp inválido/duplicado, saltos impossíveis."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..geo import haversine


def validate_batch(df: pd.DataFrame, prev: dict, bbox, max_speed_kmh=90.0, now: pd.Timestamp | None = None,
                   max_future_s=300):
    """prev: vehicle_id -> {"ts": epoch, "lat":..,"lon":..} (última posição aceita).
    Retorna (válidos, descartados) — descartados com coluna `reason`."""
    df = df.copy()
    df["reason"] = ""
    lat_min, lat_max, lon_min, lon_max = bbox
    bad = df[["ts", "lat", "lon", "vehicle_id"]].isna().any(axis=1) | (df["vehicle_id"].isin(["", "nan"]))
    df.loc[bad, "reason"] = "campo_invalido"
    out = ~df.lat.between(lat_min, lat_max) | ~df.lon.between(lon_min, lon_max)
    df.loc[out & (df.reason == ""), "reason"] = "fora_de_bh"
    if now is not None:
        fut = df.ts > now + pd.Timedelta(seconds=max_future_s)
        df.loc[fut & (df.reason == ""), "reason"] = "timestamp_futuro"
    dup = df.duplicated(["vehicle_id", "ts"], keep="first") & (df.reason == "")
    df.loc[dup, "reason"] = "duplicado"
    # duplicado/retroativo em relação à última leitura aceita, e salto fisicamente impossível
    for i, r in df[df.reason == ""].iterrows():
        p = prev.get(r.vehicle_id)
        if not p:
            continue
        t = r.ts.value / 1e9
        if t <= p["ts"]:
            df.at[i, "reason"] = "duplicado"
            continue
        dist = float(haversine(p["lat"], p["lon"], r.lat, r.lon))
        if dist / (t - p["ts"]) * 3.6 > max_speed_kmh:
            df.at[i, "reason"] = "salto_impossivel"
    ok = df[df.reason == ""].drop(columns="reason")
    return ok, df[df.reason != ""]
