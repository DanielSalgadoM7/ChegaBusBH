# manutenção do histórico: exporta partições com mais de 30 dias para Parquet (-> R2) e remove do banco.
from __future__ import annotations

import os
from datetime import datetime, timedelta

import pandas as pd
from sqlalchemy import delete, select

from . import db


def archive_old_positions(engine, out_dir: str, now: datetime | None = None, keep_days: int = 30) -> list[str]:
    now = now or datetime.now()
    cutoff = datetime(now.year, now.month, now.day) - timedelta(days=keep_days)
    os.makedirs(out_dir, exist_ok=True)
    days = pd.read_sql(select(db.positions.c.ts).where(db.positions.c.ts < cutoff), engine)
    files = []
    for day in sorted(set(pd.to_datetime(days.ts).dt.date)):
        d0, d1 = datetime(day.year, day.month, day.day), datetime(day.year, day.month, day.day) + timedelta(days=1)
        df = pd.read_sql(select(db.positions).where(db.positions.c.ts >= d0, db.positions.c.ts < d1), engine)
        path = os.path.join(out_dir, f"positions_{day.isoformat()}.parquet")
        df.to_parquet(path, index=False)
        with engine.begin() as conn:       # só remove depois de gravar o arquivo
            conn.execute(delete(db.positions).where(db.positions.c.ts >= d0, db.positions.c.ts < d1))
        files.append(path)
    return files
