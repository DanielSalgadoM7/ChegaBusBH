"""Entrada do container worker-ingestao: python -m chegabus.ingestion"""
import logging

from ..cache import make_cache
from ..config import get_settings
from ..db import init_db, make_engine
from .pbh_client import PBHClient, parse_line_map
from .worker import IngestionWorker

if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    s = get_settings()
    eng = make_engine(s.database_url)
    init_db(eng)
    cli = PBHClient(s.pbh_realtime_url, s.http_timeout_s)
    line_map = parse_line_map(cli.fetch_bytes(s.pbh_line_map_url).decode("utf-8-sig")) if s.pbh_line_map_url else {}
    IngestionWorker(eng, make_cache(s.redis_url), cli.fetch_text, line_map, s).run_forever()
