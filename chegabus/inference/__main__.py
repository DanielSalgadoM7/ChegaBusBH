"""Entrada do container worker-ia: python -m chegabus.inference"""
import logging
from datetime import datetime

from ..cache import make_cache
from ..config import get_settings
from ..db import init_db, make_engine
from ..ml.registry import ModelRegistry
from .worker import InferenceWorker

if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    s = get_settings()
    eng = make_engine(s.database_url)
    init_db(eng)
    w = InferenceWorker(eng, make_cache(s.redis_url), ModelRegistry(s.registry_dir), s)
    try:
        w.warm_speed_index(datetime.now())
    except Exception:
        logging.exception("não foi possível aquecer o índice de velocidade")
    w.run_forever()
