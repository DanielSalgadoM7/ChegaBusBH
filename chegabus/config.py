# configuração central
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default)


@dataclass
class Settings:
    # infra
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", "sqlite:///chegabus.db"))
    redis_url: str = field(default_factory=lambda: _env("REDIS_URL", ""))
    registry_dir: str = field(default_factory=lambda: _env("REGISTRY_DIR", "registry"))
    regionais_csv: str = field(default_factory=lambda: _env("REGIONAIS_CSV", ""))
    # Fontes PBH 
    pbh_realtime_url: str = field(default_factory=lambda: _env("https://temporeal.pbh.gov.br?param=C"))
    pbh_gtfs_url: str = field(default_factory=lambda: _env("PBH_GTFS_URL")) # descontinuado no site
    pbh_line_map_url: str = field(default_factory=lambda: _env("bhtrans_bdlinha.csv"))
    pbh_boarding_url: str = field(default_factory=lambda: _env("PBH_BOARDING_URL")) # não vou implementar agora
    pbh_survey_url: str = field(default_factory=lambda: _env("PBH_SURVEY_URL")) # não vou implementar agora
    http_timeout_s: float = 8.0
    # ciclos e tolerâncias
    ingest_interval_s: int = 20           
    ingest_budget_s: float = 10.0        
    stale_position_s: int = 120           
    realtime_down_after_s: int = 60        
    pred_ttl_s: int = 45
    log_every_n_cycles: int = 3
    # validação de GPS
    bh_bbox: tuple = (-20.10, -19.70, -44.15, -43.80)  
    max_speed_kmh: float = 90.0
    max_off_route_m: float = 150.0
    stop_radius_m: float = 30.0
    # seleção de dados
    min_day_coverage: float = 0.8
    min_window_days: int = 21
    pilot_lines: tuple = field(default_factory=lambda: tuple(x for x in _env("PILOT_LINES").split(",") if x))
    # modelo
    max_eta_min: float = 120.0
    min_obs_confidence: int = 30
    recent_speed_window_s: int = 900
    low_conf_widen: float = 1.5
    geocoder_enabled: bool = field(default_factory=lambda: _env("GEOCODER_ENABLED", "0") == "1")


def get_settings() -> Settings:
    return Settings()
