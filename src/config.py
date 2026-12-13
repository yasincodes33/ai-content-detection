"""Proje ayarlarını configs/paths.yaml'dan okur."""
import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


@lru_cache
def load_config(name: str = "paths.yaml") -> dict:
    with open(ROOT / "configs" / name, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if name != "paths.yaml":
        cfg["paths"] = {k: Path(v) for k, v in cfg["paths"].items()}
        return cfg

    local = ROOT / "configs" / "paths.local.yaml"
    if local.is_file():
        overrides = yaml.safe_load(local.read_text(encoding="utf-8"))
        if overrides is None:
            overrides = {}
        if not isinstance(overrides, dict) or set(overrides) - {"data_root", "paths"}:
            raise ValueError(f"{local}: yalnız data_root ve paths alanları desteklenir.")
        paths = overrides.get("paths", {})
        if not isinstance(paths, dict) or set(paths) - set(cfg["paths"]):
            raise ValueError(f"{local}: paths alanında bilinmeyen veya geçersiz yol ayarı.")
        cfg["paths"].update(paths)
        cfg["data_root"] = overrides.get("data_root", cfg["data_root"])

    data = _resolve(ROOT, cfg["data_root"], "data_root")
    cfg["data_root"] = data
    cfg["paths"] = {
        key: _resolve(ROOT if key in ("features", "results") else data, value, key)
        for key, value in cfg["paths"].items()
    }
    return cfg


def _resolve(base, value, key):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key}: boş olmayan bir yol girin.")
    return (base / Path(value).expanduser()).resolve()


def model_cache():
    """Mevcut HF_HUB_CACHE seçimi, proje ayarından önceliklidir."""
    override = os.environ.get("HF_HUB_CACHE")
    if override:
        return Path(override).expanduser().resolve()
    return load_config()["paths"]["hf_cache"]


def generators() -> list[str]:
    return list(load_config()["generators"])


def family_of(gen: str) -> str:
    return load_config()["generators"][gen]["family"]
