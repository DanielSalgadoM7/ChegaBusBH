# job diário de sincronização do GTFS
from __future__ import annotations

import logging

from ..config import get_settings
from ..db import init_db, make_engine
from ..gtfs import GTFSError, import_gtfs, parse_gtfs
from ..ingestion.pbh_client import PBHClient, PBHError

log = logging.getLogger("chegabus.gtfs")


def sync_gtfs(engine, source) -> dict:
    """source: bytes/caminho do GTFS. Arquivo inválido => importação rejeitada, versão anterior mantida (CTI-04b)."""
    try:
        data = parse_gtfs(source)
        changed = import_gtfs(engine, data)
        return {"ok": True, "changed_patterns": changed}
    except GTFSError as exc:
        log.error("GTFS rejeitado: %s", exc)
        return {"ok": False, "error": str(exc)}


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    s = get_settings()
    eng = make_engine(s.database_url)
    init_db(eng)
    try:
        print(sync_gtfs(eng, PBHClient(s.pbh_realtime_url).fetch_bytes(s.pbh_gtfs_url)))
    except PBHError as exc:
        print({"ok": False, "error": str(exc)})
