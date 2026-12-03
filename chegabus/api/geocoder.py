"""Geocodificação de endereços via Nominatim/OSM com cache em memória (a consulta é só o texto do endereço)."""
from __future__ import annotations

import requests

BH_VIEWBOX = "-44.15,-19.70,-43.80,-20.10"


class NominatimGeocoder:
    def __init__(self, user_agent="ChegaBusBH/1.0 (projeto academico PUC Minas)", timeout=4.0):
        self.ua, self.timeout, self._cache = user_agent, timeout, {}

    def geocode(self, query: str):
        key = query.strip().lower()
        if key in self._cache:
            return self._cache[key]
        try:
            r = requests.get("https://nominatim.openstreetmap.org/search", timeout=self.timeout,
                             headers={"User-Agent": self.ua},
                             params={"q": f"{query}, Belo Horizonte, MG", "format": "json", "limit": 1,
                                     "viewbox": BH_VIEWBOX, "bounded": 1})
            data = r.json()
            res = (float(data[0]["lat"]), float(data[0]["lon"])) if data else None
        except Exception:
            res = None
        self._cache[key] = res
        return res
