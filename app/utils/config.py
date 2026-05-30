from __future__ import annotations

from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Database
    database_url: str = "postgresql://flextrap:flextrap@localhost:5432/flextrap"

    # API keys
    gridstatus_api_key: str = ""
    caiso_oasis_url: str = "https://oasis.caiso.com/oasisapi/SingleZip"

    # Weather
    weather_provider: str = "open-meteo"

    # App
    environment: str = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Paths
    data_dir: Path = Path("./data")
    raw_dir: Path = Path("./data/raw")
    processed_dir: Path = Path("./data/processed")
    parquet_dir: Path = Path("./data/parquet")
    model_dir: Path = Path("./models/artifacts")

    # CAISO nodes to track
    default_nodes: str = (
        "DLAP_PGAE-APND,DLAP_SCE-APND,DLAP_SDGE-APND,"
        "TH_NP15_GEN-APND,TH_SP15_GEN-APND,TH_ZP26_GEN-APND"
    )

    # Backtest window
    backtest_start: str = "2023-01-01"
    backtest_end: str = "2024-12-31"

    @property
    def node_list(self) -> List[str]:
        return [n.strip() for n in self.default_nodes.split(",")]

    @property
    def hub_nodes(self) -> List[str]:
        return [
            "TH_NP15_GEN-APND",
            "TH_SP15_GEN-APND",
            "TH_ZP26_GEN-APND",
        ]


settings = Settings()
