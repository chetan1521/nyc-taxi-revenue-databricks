"""Paths and configuration loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
BASELINE_PATH = ROOT / "baselines" / "baseline.json"

TRIP_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{month}.parquet"
ZONE_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"


def load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass(frozen=True)
class Limits:
    run: dict[str, Any]
    sql: dict[str, Any]
    llm: dict[str, Any]


def load_limits(path: Path | None = None) -> Limits:
    return Limits(**load_yaml(path or CONFIG_DIR / "limits.yaml"))
