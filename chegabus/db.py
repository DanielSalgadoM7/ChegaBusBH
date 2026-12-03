# esquema do banco -> SQLAlchemy Core. O padrão é SQLite e em produção use PostgreSQL via DATABASE_URL
from __future__ import annotations

from sqlalchemy import (Column, DateTime, Float, Index, Integer, MetaData, String, Table,
                        create_engine)
from sqlalchemy.pool import NullPool

metadata = MetaData()

positions = Table(
    "positions", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("ts", DateTime, nullable=False),
    Column("vehicle_id", String(32), nullable=False),
    Column("line_code", String(16)),
    Column("line_number", String(16)),
    Column("direction", Integer),
    Column("lat", Float), Column("lon", Float), Column("speed", Float),
    Index("ix_pos_ts", "ts"), Index("ix_pos_veh_ts", "vehicle_id", "ts"),
)

gtfs_stops = Table("gtfs_stops", metadata, Column("stop_id", String(32), primary_key=True),
                   Column("stop_code", String(32)), Column("stop_name", String(255)),
                   Column("lat", Float), Column("lon", Float))
gtfs_routes = Table("gtfs_routes", metadata, Column("route_id", String(32), primary_key=True),
                    Column("route_number", String(32)))
gtfs_trips = Table("gtfs_trips", metadata, Column("trip_id", String(64), primary_key=True),
                   Column("route_id", String(32)), Column("service_id", String(32)),
                   Column("direction_id", Integer), Column("shape_id", String(64)))
gtfs_stop_times = Table("gtfs_stop_times", metadata, Column("trip_id", String(64), primary_key=True),
                        Column("stop_sequence", Integer, primary_key=True),
                        Column("stop_id", String(32)), Column("arrival_secs", Integer),
                        Index("ix_st_stop", "stop_id"))
gtfs_shapes = Table("gtfs_shapes", metadata, Column("shape_id", String(64), primary_key=True),
                    Column("seq", Integer, primary_key=True), Column("lat", Float), Column("lon", Float))
gtfs_calendar = Table("gtfs_calendar", metadata, Column("service_id", String(32), primary_key=True),
                      *[Column(d, Integer) for d in ("monday", "tuesday", "wednesday", "thursday",
                                                     "friday", "saturday", "sunday")])
gtfs_meta = Table("gtfs_meta", metadata, Column("version", String(64), primary_key=True),
                  Column("imported_at", DateTime))
gtfs_pattern_hash = Table("gtfs_pattern_hash", metadata, Column("route_id", String(32), primary_key=True),
                          Column("direction_id", Integer, primary_key=True), Column("hash", String(64)))

predictions_log = Table(
    "predictions_log", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("prediction_id", String(96), index=True), Column("issued_ts", DateTime, index=True),
    Column("vehicle_id", String(32)), Column("route", String(16)), Column("direction", Integer),
    Column("stop_id", String(32)), Column("target_seq", Integer),
    Column("eta_p10", Float), Column("eta_p50", Float), Column("eta_p90", Float),
    Column("lotacao", String(8)), Column("model_version", String(64)), Column("low_conf", Integer),
)
feedback = Table( 
    "feedback", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("prediction_id", String(96)), Column("line", String(16)), Column("kind", String(8)),
    Column("correct", Integer), Column("created_at", DateTime),
)
metrics = Table("metrics", metadata, Column("id", Integer, primary_key=True, autoincrement=True),
                Column("day", String(10), index=True), Column("name", String(48)),
                Column("scope", String(48)), Column("value", Float))
events = Table("events", metadata, Column("id", Integer, primary_key=True, autoincrement=True),
               Column("ts", DateTime), Column("kind", String(32)), Column("detail", String(500)))
cycle_stats = Table("cycle_stats", metadata, Column("id", Integer, primary_key=True, autoincrement=True),
                    Column("ts", DateTime), Column("duration_s", Float), Column("n_read", Integer),
                    Column("n_valid", Integer), Column("n_discarded", Integer))
boarding = Table("boarding", metadata, Column("id", Integer, primary_key=True, autoincrement=True),
                 Column("route", String(16)), Column("stop_id", String(32)),
                 Column("daytype", Integer), Column("boardings", Float))
survey = Table("survey", metadata, Column("id", Integer, primary_key=True, autoincrement=True),
               Column("route", String(16)), Column("direction", Integer), Column("hour", Integer),
               Column("daytype", Integer), Column("max_load", Float), Column("turnover", Float))


def make_engine(url: str):
    kw = {"future": True}
    if url.startswith("sqlite"):
        kw["connect_args"] = {"check_same_thread": False}
        kw["poolclass"] = NullPool
    return create_engine(url, **kw)


def init_db(engine) -> None:
    metadata.create_all(engine)


def records(df) -> list[dict]:
    import pandas as pd
    out = df.to_dict("records")
    for r in out:
        for k, v in r.items():
            if isinstance(v, pd.Timestamp):
                r[k] = v.to_pydatetime()
    return out
