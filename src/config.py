"""Proje ayarlarını configs/paths.yaml'dan okur."""
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


@lru_cache
def load_config(name: str = "paths.yaml") -> dict:
    with open(ROOT / "configs" / name, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: Path(v) for k, v in cfg["paths"].items()}
    return cfg


def generators() -> list[str]:
    return list(load_config()["generators"])


def family_of(gen: str) -> str:
    return load_config()["generators"][gen]["family"]
