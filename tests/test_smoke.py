"""Duman testleri: torch gerektirmeyen modüller import ediliyor mu, temel fonksiyonlar beklenen değeri veriyor mu.

Veri ya da GPU gerekmez; CI'da (GitHub Actions) ve yerelde `pytest` ile çalışır.
"""
import importlib
import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.metrics import roc_auc_score

MODULES = ["src.config", "src.utils", "src.data.jpeg_info", "src.data.listing", "src.data.fingerprint",
           "src.data.noise", "src.data.splits", "src.eval.metrics", "src.eval.protocols", "src.models.linear",
           "src.features.degradations"]


@pytest.mark.parametrize("name", MODULES)
def test_import(name):
    importlib.import_module(name)


def test_config():
    from src.config import family_of, generators, load_config
    assert len(generators()) == 8
    assert family_of("biggan") == "gan"
    assert "results" in load_config()["paths"]


def test_jpeg_info_q96_444():
    from src.data.jpeg_info import jpeg_info
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(
        buf, "JPEG", quality=96, subsampling=0)
    buf.seek(0)
    assert jpeg_info(buf) == ("JPEG", 96, "4:4:4", "RGB")


def test_stable_u_deterministic():
    from src.data.splits import stable_u
    keys = pd.Series(["a", "b", "c"])
    u1, u2 = stable_u(keys, 42), stable_u(keys, 42)
    assert np.array_equal(u1, u2)
    assert ((u1 >= 0) & (u1 < 1)).all()
    assert not np.array_equal(u1, stable_u(keys, 43))


def test_compute_metrics_perfect():
    from src.eval.metrics import compute_metrics
    d = compute_metrics([0, 0, 1, 1], [-2.0, -1.0, 1.0, 2.0])
    assert d["auc"] == 1.0 and d["balanced_acc"] == 1.0 and d["real_acc"] == 1.0 and d["fake_acc"] == 1.0


def test_auc_rows_matches_sklearn():
    from src.eval.metrics import _auc_rows
    rng = np.random.default_rng(0)
    y = np.tile(np.r_[np.zeros(50), np.ones(50)].astype(int), (3, 1))
    S = rng.normal(size=(3, 100)) + y
    assert np.allclose(_auc_rows(y, S), [roc_auc_score(y[i], S[i]) for i in range(3)])


def test_auc_rows_large_no_overflow():
    """Resmî test havuzu boyutunda (50k + 50k) int32 taşması olmamalı (Windows, numpy 1.x)."""
    from src.eval.metrics import _auc_rows
    rng = np.random.default_rng(0)
    y = np.tile(np.r_[np.zeros(50_000), np.ones(50_000)].astype(np.int32), (2, 1))
    S = rng.normal(size=(2, 100_000)) + y
    assert np.allclose(_auc_rows(y, S), [roc_auc_score(y[i], S[i]) for i in range(2)])


def test_build_table_rows():
    from src.eval.metrics import build_table
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"generator": np.repeat(["sd14", "adm"], 40), "label": np.tile(np.r_[[0] * 20, [1] * 20], 2)})
    df["score"] = rng.normal(size=len(df)) + 2 * df.label
    t = build_table(df, exclude=("sd14",), B=50)
    assert {"sd14", "adm", "pool (all images)"} <= set(t.row)
    assert t.loc[t.row == "sd14", "kind"].item() == "cell (train)"


def test_fit_head_separable():
    from src.models.linear import fit_head
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(200), np.ones(200)].astype(int)
    X = rng.normal(size=(400, 8)) + y[:, None]
    h = fit_head(X[::2], y[::2], X[1::2], y[1::2], fine=2)
    assert roc_auc_score(y[1::2], h.score(X[1::2])) > 0.95


def test_concat_keys():
    from src.eval.protocols import concat_keys
    X = {"a": np.ones((5, 3)), "b": np.zeros((5, 2))}
    assert concat_keys(X, "a+b").shape == (5, 5)
    assert concat_keys(X, "a").shape == (5, 3)


def test_degradations_deterministic():
    from src.features.degradations import VIEWS, apply_view
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (96, 96, 3), dtype=np.uint8))
    assert apply_view(img, "clean", "x.jpg", 0) is img
    for view in VIEWS:
        a = np.asarray(apply_view(img, view, "x.jpg", 0))
        b = np.asarray(apply_view(img, view, "x.jpg", 0))
        assert np.array_equal(a, b)
        
def test_g6_views():
    from src.features.degradations import G6, SELECTION, VIEWS, apply_view, chain_plan
    assert set(G6) <= set(VIEWS)
    assert all(G6[v][0] == "seen" for v in SELECTION)
    assert {g for g, _ in G6.values()} == {"seen", "unseen", "mixed"}
    img = Image.fromarray(np.random.default_rng(1).integers(0, 256, (64, 80, 3), dtype=np.uint8))
    plan = chain_plan("g6_chain3", "x.jpg", 0)
    assert len(plan) == 3 and len({op for op, _ in plan}) == 3
    assert apply_view(img, "g6_scale0p5", "x.jpg", 0).size == (40, 32)
