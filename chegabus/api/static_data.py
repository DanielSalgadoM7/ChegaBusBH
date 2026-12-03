"""Dados estáticos do GTFS em memória para a API (paradas, linhas por parada), recarregados quando a versão muda."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sqlalchemy import select

from .. import db
from ..geo import haversine
from ..gtfs import gtfs_version, load_patterns, load_regionais


class StaticData:
    def __init__(self, engine, regionais_csv: str = "", refresh_s: float = 60.0):
        self.engine, self.regionais_csv, self.refresh_s = engine, regionais_csv, refresh_s
        self._v, self._checked = None, 0.0
        self.stops = pd.DataFrame(columns=["stop_id", "stop_code", "stop_name", "lat", "lon"])
        self.lines_by_stop: dict[str, list] = {}
        self.patterns = {}
        self.refresh(force=True)

    def refresh(self, force=False):
        if not force and time.time() - self._checked < self.refresh_s:
            return
        self._checked = time.time()
        v = gtfs_version(self.engine)
        if v == self._v and not force:
            return
        self._v = v
        self.stops = pd.read_sql(select(db.gtfs_stops), self.engine)
        self.patterns = load_patterns(self.engine, load_regionais(self.regionais_csv))
        lbs: dict[str, list] = {}
        for pat in self.patterns.values():
            for sid in pat.stop_ids:
                lbs.setdefault(sid, []).append((pat.number, pat.direction))
        self.lines_by_stop = lbs

    def get(self, stop_id: str):
        r = self.stops[self.stops.stop_id == stop_id]
        return None if r.empty else r.iloc[0]

    def by_code(self, q: str):
        q = q.strip()
        return self.stops[(self.stops.stop_id == q) | (self.stops.stop_code == q)]

    def by_name(self, q: str, limit=20):
        toks = [t for t in q.lower().replace(",", " ").split() if t]
        if not toks:
            return self.stops.iloc[0:0]
        names = self.stops.stop_name.str.lower()
        mask = np.ones(len(names), bool)
        for t in toks:
            mask &= names.str.contains(t, regex=False).to_numpy()
        return self.stops[mask].head(limit)

    def nearby(self, lat: float, lon: float, radius_m=500.0, limit=10) -> pd.DataFrame:
        """A coordenada só existe em memória durante a chamada"""
        d = haversine(lat, lon, self.stops.lat.values, self.stops.lon.values)
        out = self.stops.assign(distancia_m=d)
        return out[out.distancia_m <= radius_m].sort_values("distancia_m").head(limit)
