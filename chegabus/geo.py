# geometria -> map-matching pra saber a localização do ônibus na rota, e cálculo de distâncias
from __future__ import annotations

import numpy as np

R_EARTH = 6_371_000.0


def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


class Polyline:

    def __init__(self, lat, lon):
        self.lat = np.asarray(lat, float)
        self.lon = np.asarray(lon, float)
        self.lat0 = float(self.lat.mean())
        self.kx = np.pi / 180 * R_EARTH * np.cos(np.radians(self.lat0))
        self.ky = np.pi / 180 * R_EARTH
        self.x, self.y = self._xy(self.lat, self.lon)
        self.dx, self.dy = np.diff(self.x), np.diff(self.y)
        self.seglen = np.hypot(self.dx, self.dy)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seglen)])

    @property
    def length(self) -> float:
        return float(self.cum[-1])

    def _xy(self, lat, lon):
        return (np.asarray(lon, float) - self.lon[0]) * self.kx, (np.asarray(lat, float) - self.lat[0]) * self.ky

    def project(self, lat, lon):
        x, y = self._xy(lat, lon)
        l2 = np.where(self.seglen == 0, 1.0, self.seglen ** 2)
        t = ((x[:, None] - self.x[:-1]) * self.dx + (y[:, None] - self.y[:-1]) * self.dy) / l2
        t = np.clip(t, 0.0, 1.0)
        px = self.x[:-1] + t * self.dx
        py = self.y[:-1] + t * self.dy
        d = np.hypot(x[:, None] - px, y[:, None] - py)
        idx = d.argmin(axis=1)
        r = np.arange(len(x))
        s = self.cum[idx] + t[r, idx] * self.seglen[idx]
        return s, d[r, idx]

    def point_at(self, s):
        s = np.clip(np.asarray(s, float), 0, self.length)
        i = np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.seglen) - 1)
        f = (s - self.cum[i]) / np.where(self.seglen[i] == 0, 1, self.seglen[i])
        x = self.x[i] + f * self.dx[i]
        y = self.y[i] + f * self.dy[i]
        return self.lat[0] + y / self.ky, self.lon[0] + x / self.kx
