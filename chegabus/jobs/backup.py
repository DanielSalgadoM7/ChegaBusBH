# Backup diário (pg_dump) e arquivamento de partições >30 dias em Parquet, com envio opcional ao R2 (S3-compatível).
from __future__ import annotations

import logging
import os
import subprocess
from datetime import datetime

from ..config import get_settings
from ..db import make_engine
from ..maintenance import archive_old_positions

log = logging.getLogger("chegabus.backup")


def upload_r2(path: str, key: str) -> bool:
    if not os.getenv("R2_ENDPOINT"):
        return False
    import boto3
    s3 = boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT"], aws_access_key_id=os.environ["R2_KEY"],
                      aws_secret_access_key=os.environ["R2_SECRET"])
    s3.upload_file(path, os.environ["R2_BUCKET"], key)
    return True


def run_backup(out_dir: str = "/tmp/backup", now: datetime | None = None) -> dict:
    s, now = get_settings(), now or datetime.now()
    os.makedirs(out_dir, exist_ok=True)
    res = {"dump": None, "parquet": [], "uploaded": 0}
    if s.database_url.startswith("postgresql"):
        dump = os.path.join(out_dir, f"chegabus_{now:%Y%m%d}.sql.gz")
        url = s.database_url.replace("+psycopg2", "")
        subprocess.run(f"pg_dump '{url}' | gzip > '{dump}'", shell=True, check=True)
        res["dump"] = dump
        res["uploaded"] += upload_r2(dump, f"backups/{os.path.basename(dump)}")
    res["parquet"] = archive_old_positions(make_engine(s.database_url), out_dir, now)
    for f in res["parquet"]:
        res["uploaded"] += upload_r2(f, f"parquet/{os.path.basename(f)}")
    log.info("backup: %s", res)
    return res


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    print(run_backup())
