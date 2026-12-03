"""API de Serviço: lê resultados prontos do cache. Execução:
    uvicorn chegabus.api.main:create_app --factory --no-access-log   (sem log de acesso: não grava IP/coordenadas)"""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from fastapi import Body, FastAPI, Query
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import insert, select, text

from .. import db
from ..cache import make_cache
from ..calendar_utils import to_epoch
from ..config import get_settings
from ..gtfs import scheduled_arrivals
from ..ml.registry import ModelRegistry
from .geocoder import NominatimGeocoder
from .static_data import StaticData

AVISO_IA = "Os horários e a lotação são estimativas produzidas por Inteligência Artificial e sujeitas a variações de trânsito."
MSG_FALLBACK = "Horário Programado (Sem Tempo Real)"


class FeedbackIn(BaseModel):
    model_config = ConfigDict(extra="forbid")           # nenhum campo extra (IP, device...) é aceito
    prediction_id: str = Field(min_length=1, max_length=96)
    linha: str = Field(min_length=1, max_length=16)
    correta: bool
    tipo: Literal["eta", "lotacao"] = "eta"


class ProximasIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    raio_m: float = Field(default=500, gt=0, le=2000)


def _stop_json(r, dist=None):
    d = {"stop_id": r.stop_id, "codigo": r.stop_code, "nome": r.stop_name, "lat": float(r.lat), "lon": float(r.lon)}
    if dist is not None:
        d["distancia_m"] = round(float(dist), 1)
    return d


def create_app(engine=None, cache=None, now_fn=None, geocoder=None, registry=None,
               static_refresh_s: float = 60.0) -> FastAPI:
    s = get_settings()
    engine = engine or db.make_engine(s.database_url)
    cache = cache if cache is not None else make_cache(s.redis_url)
    now_fn = now_fn or datetime.now
    if geocoder is None and s.geocoder_enabled:
        geocoder = NominatimGeocoder()
    static = StaticData(engine, s.regionais_csv, static_refresh_s)
    app = FastAPI(title="ChegaBus BH", version="1.0.0")

    def _static():
        try:
            static.refresh()
        except Exception:      # GTFS indisponível momentaneamente: mantém o que já está em memória
            pass
        return static

    # ---------------------------------------------------------------- busca
    @app.get("/paradas")
    def buscar(q: str = Query(min_length=1, max_length=120)):
        st = _static()
        res = st.by_code(q)
        if res.empty:
            res = st.by_name(q)
        if res.empty and geocoder is not None:
            pt = geocoder.geocode(q)
            if pt:
                near = st.nearby(pt[0], pt[1])
                return {"paradas": [_stop_json(r, r.distancia_m) for r in near.itertuples()], "mensagem": None}
        if res.empty:
            return {"paradas": [], "mensagem": "Parada não encontrada."}
        return {"paradas": [_stop_json(r) for r in res.itertuples()], "mensagem": None}

    @app.post("/paradas/proximas")      # POST: coordenadas não aparecem em URL/log; não são persistida
    def proximas(body: ProximasIn):
        near = _static().nearby(body.lat, body.lon, body.raio_m)
        return {"paradas": [_stop_json(r, r.distancia_m) for r in near.itertuples()],
                "mensagem": None if len(near) else "Nenhuma parada próxima. Tente a busca por endereço ou número."}

    # ---------------------------------------------------------------- linhas
    @app.get("/paradas/{stop_id}/linhas")
    def linhas(stop_id: str):
        st = _static()
        if st.get(stop_id) is None:
            return JSONResponse({"detail": "Parada não encontrada."}, status_code=404)
        return {"stop_id": stop_id, "linhas": [{"linha": n, "sentido": d} for n, d in sorted(st.lines_by_stop.get(stop_id, []))]}

    # ---------------------------------------------------------------- previsões
    def _realtime_ok(now_e: float) -> bool:
        try:
            last = cache.get("ingest:last_ok")
            return bool(last is not None and now_e - last <= s.realtime_down_after_s and cache.get("inference:ok", now=now_e))
        except Exception:
            return False

    def _fallback_items(stop_id, now, only=None):
        items = []
        try:
            for a in scheduled_arrivals(engine, stop_id, now):
                if only is not None and (a["route"], a["direction"]) not in only:
                    continue
                items.append({"prediction_id": None, "linha": a["route"], "sentido": a["direction"], "veiculo": None,
                              "eta_min": round(a["eta_min"], 1), "intervalo_min": None, "lotacao": None,
                              "confianca": None, "tempo_real": False, "aviso": MSG_FALLBACK})
        except Exception:
            pass
        return items

    @app.get("/paradas/{stop_id}/previsoes")
    def previsoes(stop_id: str):
        st = _static()
        if st.get(stop_id) is None:
            return JSONResponse({"detail": "Parada não encontrada."}, status_code=404)
        now = now_fn()
        now_e = to_epoch(now)
        items, modo = [], "tempo_real"
        if _realtime_ok(now_e):
            try:
                preds = cache.get(f"pred:{stop_id}", now=now_e) or []
            except Exception:
                preds = []
            have = set()
            for p in preds:
                age = (now_e - p["issued"]) / 60
                p50 = max(0.0, p["p50"] - age)
                have.add((p["route"], p["direction"]))
                items.append({"prediction_id": p["prediction_id"], "linha": p["route"], "sentido": p["direction"],
                              "veiculo": p["vehicle_id"], "eta_min": round(p50, 1),
                              "intervalo_min": [round(max(0.0, p["p10"] - age), 1), round(max(p50, p["p90"] - age), 1)],
                              "lotacao": p["lotacao"], "confianca": "baixa" if p["low_conf"] else "normal",
                              "tempo_real": True, "aviso": "Baixa confiabilidade" if p["low_conf"] else None})
            missing = {l for l in st.lines_by_stop.get(stop_id, [])} - have   # linhas sem veículo com IA: horário programado
            items += _fallback_items(stop_id, now, only=missing)
            if not any(i["tempo_real"] for i in items):
                modo = "horario_programado"
        else:
            items, modo = _fallback_items(stop_id, now), "horario_programado"
        items.sort(key=lambda i: i["eta_min"])
        return {"stop_id": stop_id, "modo": modo, "mensagem": MSG_FALLBACK if modo == "horario_programado" else None,
                "aviso_ia": AVISO_IA, "previsoes": items, "gerado_em": now.isoformat(timespec="seconds")}

    @app.get("/linhas/{linha}/pontualidade")
    def pontualidade(linha: str):
        """Histórico recente (últimos 7 dias registrados) de pontualidade da linha."""
        with engine.connect() as c:
            rows = c.execute(text("SELECT day, value FROM metrics WHERE name='pontualidade' AND scope=:s "
                                  "ORDER BY day DESC LIMIT 7"), {"s": f"linha:{linha}"}).all()
        return {"linha": linha, "dias": [{"dia": d, "pontuais_pct": round(v, 1)} for d, v in rows],
                "media_pct": round(sum(v for _, v in rows) / len(rows), 1) if rows else None}

    # ---------------------------------------------------------------- feedback
    @app.post("/feedback", status_code=201)
    def feedback(body: FeedbackIn):
        with engine.begin() as conn:
            conn.execute(insert(db.feedback).values(prediction_id=body.prediction_id, line=body.linha, kind=body.tipo,
                                                    correct=int(body.correta), created_at=now_fn()))
        return {"ok": True}

    # ---------------------------------------------------------------- operação
    @app.get("/health")
    def health():
        version = None
        try:
            version = (registry or ModelRegistry(s.registry_dir)).aliases().get("production")
        except Exception:
            pass
        return {"status": "ok", "tempo_real": _realtime_ok(to_epoch(now_fn())), "modelo": version}

    @app.get("/sobre")
    def sobre():
        return {"fonte": "Portal de Dados Abertos da PBH (BHTRANS): tempo real, GTFS, embarque e sobe/desce.",
                "metodologia": "ETA por Gradient Boosting (LightGBM) com regressão quantílica por segmento, somado até a "
                               "parada; intervalo calibrado empiricamente; lotação por classificador LightGBM.",
                "aviso_ia": AVISO_IA, "privacidade": "Sem login. A localização é usada só na consulta e descartada; feedback anônimo."}

    @app.get("/metrics", response_class=PlainTextResponse)
    def prom_metrics():
        lines = []
        try:
            with engine.connect() as c:
                day = c.execute(text("SELECT MAX(day) FROM metrics")).scalar()
                if day:
                    for name, scope, v in c.execute(text("SELECT name, scope, value FROM metrics WHERE day=:d"), {"d": day}):
                        lines.append(f'chegabus_{name}{{scope="{scope}"}} {v}')
                dur = c.execute(select(db.cycle_stats.c.duration_s).order_by(db.cycle_stats.c.id.desc()).limit(1)).scalar()
                if dur is not None:
                    lines.append(f"chegabus_ingest_cycle_seconds {dur}")
        except Exception:
            pass
        return "\n".join(lines) + "\n"

    import os
    app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static"), html=True), name="web")
    return app
