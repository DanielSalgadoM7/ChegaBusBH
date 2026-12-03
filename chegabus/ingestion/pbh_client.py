"""Cliente do Portal de Dados Abertos da PBH e parser do CSV de tempo real."""
from __future__ import annotations

import io

import pandas as pd
import requests


class PBHError(Exception):
    """Falha ao obter/ler dados da PBH (timeout, HTTP 5xx, conteúdo inválido)."""


class PBHClient:
    def __init__(self, url: str, timeout: float = 8.0):
        self.url, self.timeout = url, timeout

    def fetch_text(self) -> str:
        try:
            r = requests.get(self.url, timeout=self.timeout)
            r.raise_for_status()
        except requests.RequestException as exc:
            raise PBHError(f"falha ao baixar tempo real: {exc}") from exc
        return r.content.decode("utf-8-sig", errors="replace")

    def fetch_bytes(self, url: str) -> bytes:
        try:
            r = requests.get(url, timeout=max(self.timeout, 60))
            r.raise_for_status()
        except requests.RequestException as exc:
            raise PBHError(f"falha ao baixar {url}: {exc}") from exc
        return r.content


# Layout assumido do CSV (EV;HR;LT;LG;NV;VL;NL;DG;SV;DT). CONFIRME no recurso real do portal.
COLUMN_MAP = {"HR": "ts", "LT": "lat", "LG": "lon", "NV": "vehicle_id", "VL": "speed",
              "NL": "line_code", "SV": "direction"}


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def parse_realtime_csv(text: str) -> pd.DataFrame:
    if not text or not text.strip():
        raise PBHError("resposta vazia")
    sep = ";" if text.splitlines()[0].count(";") >= text.splitlines()[0].count(",") else ","
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str)
    except Exception as exc:
        raise PBHError(f"CSV inválido: {exc}") from exc
    df.columns = [c.strip().upper() for c in df.columns]
    missing = [c for c in COLUMN_MAP if c not in df.columns]
    if missing:
        raise PBHError(f"colunas ausentes: {missing}")
    df = df.rename(columns=COLUMN_MAP)[list(COLUMN_MAP.values())].copy()
    df["ts"] = pd.to_datetime(df["ts"].str.strip(), format="%Y%m%d%H%M%S", errors="coerce")
    for c in ("lat", "lon", "speed"):
        df[c] = _num(df[c])
    df["direction"] = _num(df["direction"])
    df["vehicle_id"] = df["vehicle_id"].astype(str).str.strip()
    df["line_code"] = df["line_code"].astype(str).str.strip()
    return df


def parse_line_map(text: str) -> dict[str, str]:
    """CSV de conversão código->número da linha (colunas: codigo, numero)."""
    df = pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]
    return dict(zip(df["codigo"].str.strip(), df["numero"].str.strip()))
