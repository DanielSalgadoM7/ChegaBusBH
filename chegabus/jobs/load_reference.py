# carga mensal de embarque e sobe/desce. Uso: python -m chegabus.jobs.load_reference"""
import logging

from ..config import get_settings
from ..db import init_db, make_engine
from ..ingestion.loaders import load_boarding, load_survey
from ..ingestion.pbh_client import PBHClient

if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    s = get_settings()
    eng = make_engine(s.database_url)
    init_db(eng)
    cli = PBHClient(s.pbh_realtime_url)
    if s.pbh_boarding_url:
        print("embarque:", load_boarding(eng, cli.fetch_bytes(s.pbh_boarding_url).decode("utf-8-sig")))
    if s.pbh_survey_url:
        print("sobe/desce:", load_survey(eng, cli.fetch_bytes(s.pbh_survey_url).decode("utf-8-sig")))
