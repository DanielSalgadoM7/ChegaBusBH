# agendador simples do container 'jobs': GTFS diário (04:00), monitoramento diário (05:00), retreino semanal (dom 03:00)."""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta

from ..config import get_settings
from ..db import init_db, make_engine
from ..ml.registry import ModelRegistry

log = logging.getLogger("chegabus.scheduler")


def main():  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    from ..ingestion.pbh_client import PBHClient
    from ..monitor import check_alerts, compute_daily_metrics, compute_punctuality, retrain_triggers
    from .backup import run_backup
    from .retrain import run_retrain
    from .sync_gtfs import sync_gtfs
    s = get_settings()
    eng = make_engine(s.database_url)
    init_db(eng)
    done: set = set()
    while True:
        now = datetime.now()
        key = lambda name: (name, now.date())  # noqa: E731
        try:
            if now.hour == 4 and key("gtfs") not in done:
                done.add(key("gtfs"))
                sync_gtfs(eng, PBHClient(s.pbh_realtime_url).fetch_bytes(s.pbh_gtfs_url))
            if now.hour == 5 and key("mon") not in done:
                done.add(key("mon"))
                y = (now - timedelta(days=1)).date()
                compute_daily_metrics(eng, y, s)
                compute_punctuality(eng, y, s)
                for a in check_alerts(eng, y):
                    log.warning("ALERTA: %s", a)
                trig = retrain_triggers(eng, y)          # gatilhos extraordinários antecipam o retreino
                if trig and key("retrain") not in done:
                    log.warning("retreino antecipado: %s", trig)
                    done.add(key("retrain"))
                    run_retrain(eng, ModelRegistry(s.registry_dir), settings=s)
            if now.hour == 2 and key("backup") not in done:
                done.add(key("backup"))
                run_backup(now=now)
            if now.weekday() == 6 and now.hour == 3 and key("retrain") not in done:
                done.add(key("retrain"))
                run_retrain(eng, ModelRegistry(s.registry_dir), settings=s)
        except Exception:
            log.exception("falha em job agendado")
        time.sleep(60)


if __name__ == "__main__":  # pragma: no cover
    main()
