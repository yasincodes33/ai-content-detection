"""Yerel ayarların ve çevrimdışı kurulum kontrolünün küçük dosyalarla sınanması."""
import hashlib

import pytest
import yaml

from src import config
from scripts.check_setup import verify


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "copy"
    folder = root / "configs"
    folder.mkdir(parents=True)
    (folder / "paths.yaml").write_bytes((config.ROOT / "configs/paths.yaml").read_bytes())
    monkeypatch.setattr(config, "ROOT", root)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    config.load_config.cache_clear()
    yield root
    config.load_config.cache_clear()


def test_move_project(project):
    paths = config.load_config()["paths"]
    assert paths["features"] == project / "features"
    assert paths["results"] == project / "results"
    assert paths["genimage_pool"] == project.parent / "GenImage"


def test_local_paths(project, monkeypatch):
    settings = {"data_root": "../data", "paths": {"hf_cache": "models", "results": "output"}}
    (project / "configs/paths.local.yaml").write_text(yaml.safe_dump(settings), encoding="utf-8")
    assert config.model_cache() == project.parent / "data/models"
    assert config.load_config()["paths"]["results"] == project / "output"
    monkeypatch.setenv("HF_HUB_CACHE", str(project / "cache"))
    assert config.model_cache() == project / "cache"


def test_invalid_override(project):
    (project / "configs/paths.local.yaml").write_text("paths: {typo: wrong}", encoding="utf-8")
    with pytest.raises(ValueError):
        config.load_config()


def test_integrity(tmp_path):
    file = tmp_path / "head"
    expected = hashlib.sha256(b"original").hexdigest()
    with pytest.raises(FileNotFoundError):
        verify(file, expected)
    file.write_bytes(b"original")
    verify(file, expected)
    file.write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify(file, expected)
