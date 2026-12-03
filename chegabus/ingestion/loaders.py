"""Carga dos conjuntos mensais/pontuais: estimativa de embarque por parada e pesquisa sobe/desce.
Colunas esperadas (CONFIRME com os recursos reais do portal e ajuste COLS_*):
  embarque: linha, parada, tipo_dia (util|sabado|domingo), embarque
  sobe/desce: linha, sentido (0/1), hora, tipo_dia, max_passageiros, fator_rotatividade"""
from __future__ import annotations

import io
import unicodedata

import pandas as pd
from sqlalchemy import delete

from .. import db

DAYMAP = {"util": 0, "dia util": 0, "sabado": 1, "domingo": 2, "feriado": 3}
COLS_BOARDING = {"linha": "route", "parada": "stop_id", "tipo_dia": "daytype", "embarque": "boardings"}
COLS_SURVEY = {"linha": "route", "sentido": "direction", "hora": "hour", "tipo_dia": "daytype",
               "max_passageiros": "max_load", "fator_rotatividade": "turnover"}


class LoadError(Exception):
    pass


def _norm(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", str(s).strip().lower()) if not unicodedata.combining(c))


def _read(src, cols: dict) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.StringIO(src) if isinstance(src, str) and "\n" in src else src,
                         sep=None, engine="python", dtype=str, encoding="utf-8-sig")
    except Exception as exc:
        raise LoadError(f"CSV ilegível: {exc}") from exc
    df.columns = [_norm(c).replace(" ", "_") for c in df.columns]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise LoadError(f"colunas ausentes: {missing}")
    df = df[list(cols)].rename(columns=cols)
    df["daytype"] = df["daytype"].map(lambda v: DAYMAP.get(_norm(v)))
    for c in df.columns:
        if c not in ("route", "stop_id"):
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    df = df.dropna()
    if df.empty:
        raise LoadError("nenhuma linha válida")
    df["route"] = df["route"].astype(str).str.strip()
    return df


def load_boarding(engine, src) -> int:
    df = _read(src, COLS_BOARDING)
    df["daytype"] = df["daytype"].astype(int)
    with engine.begin() as conn:
        conn.execute(delete(db.boarding))
        df.to_sql("boarding", conn, if_exists="append", index=False)
    return len(df)


def load_survey(engine, src) -> int:
    df = _read(src, COLS_SURVEY)
    for c in ("direction", "hour", "daytype"):
        df[c] = df[c].astype(int)
    with engine.begin() as conn:
        conn.execute(delete(db.survey))
        df.to_sql("survey", conn, if_exists="append", index=False)
    return len(df)
