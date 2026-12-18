"""Configuration loading utilities."""
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ProjectConfig(BaseModel):
    name: str
    version: str


class DataConfig(BaseModel):
    raw_root: Path = Path("data/raw")
    processed_root: Path = Path("data/processed")
    cache_root: Path = Path("data/cache")
    metadata_root: Path = Path("data/metadata")


class LoggingConfig(BaseModel):
    level: str = "INFO"
    format: str = "%(asctime)s %(levelname)s %(name)s: %(message)s"


class ProvidersConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    mock: dict[str, Any] = Field(default_factory=dict)
    parquet: dict[str, Any] = Field(default_factory=dict)


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    project: ProjectConfig
    data: DataConfig = Field(default_factory=DataConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    providers: ProvidersConfig = Field(default_factory=ProvidersConfig)
    backtest: dict[str, Any] = Field(default_factory=dict)
    strategy: dict[str, Any] = Field(default_factory=dict)
    portfolio: dict[str, Any] = Field(default_factory=dict)
    execution: dict[str, Any] = Field(default_factory=dict)
    risk: dict[str, Any] = Field(default_factory=dict)
    paper_trading: dict[str, Any] = Field(default_factory=dict)
    research: dict[str, Any] = Field(default_factory=dict)


def load_config(path: Path) -> AppConfig:
    """Load YAML configuration file into AppConfig."""
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return AppConfig(**raw)
