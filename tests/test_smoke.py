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
           "src.features.degradations", "src.explain.patches", "src.explain.card", "src.explain.anlatim"]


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
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (128, 128, 3), dtype=np.uint8))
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


def test_t1_patch_shuffle():
    from src.features.degradations import POST, T1, VIEWS, apply_view

    def tiles(a, p):
        h, w, c = a.shape
        return a.reshape(h // p, p, w // p, p, c).transpose(0, 2, 1, 3, 4).reshape(-1, p, p, c)

    assert set(T1) <= set(VIEWS) and all(POST[v] == v for v in T1)
    x = np.random.default_rng(2).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    img = Image.fromarray(x)
    assert np.array_equal(np.asarray(apply_view(img, "t1_id", "x.jpg", 0)), x)          # boş karıştırma: birebir aynı
    for p in (128, 64, 32, 16):
        y = np.asarray(apply_view(img, f"t1_ps{p}", "x.jpg", 0))
        a, b = tiles(x, p), tiles(y, p)
        assert sorted(map(bytes, a)) == sorted(map(bytes, b))                              # aynı kare kümesi
        assert not any(np.array_equal(a[i], b[i]) for i in range(len(a)))                  # hiçbiri yerinde değil
        assert not np.array_equal(y, np.asarray(apply_view(img, f"t1_ps{p}", "y.jpg", 0)))  # görüntüye göre değişir
    with pytest.raises(ValueError):
        apply_view(Image.fromarray(x[:250]), "t1_ps16", "x.jpg", 0)                       # 16'ya bölünmeyen boyut


def test_t1aug():
    from src.features.degradations import POST, apply_view

    def tiles(a, p):
        return a.reshape(256 // p, p, 256 // p, p, 3).transpose(0, 2, 1, 3, 4).reshape(-1, p, p, 3)

    assert POST["t1aug"] == "t1aug"
    x = np.random.default_rng(3).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    img = Image.fromarray(x)
    sizes = []
    for i in range(40):
        y = np.asarray(apply_view(img, "t1aug", f"k{i}.jpg", 0))
        a, b = tiles(x, 32), tiles(y, 32)
        assert sorted(map(bytes, a)) == sorted(map(bytes, b))                              # aynı kare kümesi
        assert not any(np.array_equal(a[j], b[j]) for j in range(len(a)))                  # hiçbiri yerinde değil
        same64 = sorted(map(bytes, tiles(x, 64))) == sorted(map(bytes, tiles(y, 64)))      # 64'lük bloklar bütün mü
        sizes.append(64 if same64 else 32)
    assert set(sizes) == {32, 64}                                                          # iki boy da çıkıyor


def test_t2_color_match():
    from src.features.color_match import block_assign, exact_hist, same_channels, same_colors
    rng = np.random.default_rng(5)
    r = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    f = np.clip(r.astype(int) + rng.integers(-20, 21, r.shape), 0, 255).astype(np.uint8)
    assert (exact_hist(r, r) == r).all() and (block_assign(r, r, 8) == r).all()    # kendine eşleme değiştirmez
    assert not same_channels(f, r)
    assert same_channels(exact_hist(f, r), r)                                       # kanal başına birebir
    for b in (2, 4, 8, 16):
        assert same_colors(block_assign(f, r, b), r, b)                             # her blokta tam renk kümesi aynı
    assert (block_assign(f, r, 1) == r).all()                                       # blok 1 = gerçeğin kendisi


def test_xai_patches():
    from src.explain.patches import (NP, auc_rows, block_mask, center_order, lap_energy, occlusion_masks, order_desc,
                                     spearman_rows, tiles, to_pixels, top_mask)
    rng = np.random.default_rng(6)
    v = rng.normal(size=(4, NP))
    m = np.stack([block_mask(r, c, 8) for r, c in ((0, 0), (8, 8), (3, 5), (8, 0))])
    assert np.allclose(auc_rows(v, m), [roc_auc_score(m[i], v[i]) for i in range(4)])
    assert np.allclose(spearman_rows(v, v), 1) and np.allclose(spearman_rows(v, -v), -1)
    assert top_mask(order_desc(v[0]), 51).sum() == 51 and v[0][top_mask(order_desc(v[0]), 1)] == v[0].max()
    assert set(center_order()[:4]) == {7 * 16 + 7, 7 * 16 + 8, 8 * 16 + 7, 8 * 16 + 8}
    o = occlusion_masks(8)
    assert o.shape == (64, NP) and (o.sum(0) == 1).all() and (o.sum(1) == 4).all()
    px = to_pixels(block_mask(3, 5, 4))
    assert px.shape == (256, 256) and px[48:112, 80:144].all() and px.sum() == 64 * 64
    x = np.zeros((256, 256, 3), np.uint8)
    x[:16, 16:32] = rng.integers(0, 256, (16, 16, 3))                                # yalnız 1 no'lu yama dokulu
    assert lap_energy(x).argmax() == 1 and tiles(x)[1].any() and not tiles(x)[2].any()


def test_kanit_karti():
    import json
    import xml.etree.ElementTree as ET
    from src.explain.card import UYARI, esik_yukle, gosterge_svg, karar_ver, kart_yap, metin, s4_of, yogunluk, yuzde
    e = esik_yukle()
    assert abs(e.t4 + 1.1401) < 1e-4 and abs(1 / (1 + np.exp(-e.t4)) - 0.242) < 1e-3      # §8.32 KARAR: %2 bütçe
    assert karar_ver(e.b, -9, e) == ("sahte", "g3") and karar_ver((e.a + e.b) / 2, -9, e) == ("emin değilim", "sinir")
    assert karar_ver(e.a, e.t4 - 1e-6, e) == ("gerçek", "g3") and karar_ver(e.a, e.t4, e) == ("emin değilim", "g4")
    assert karar_ver(5, 50, e) == ("sahte", "g3")                                # ikinci model yalnız gerçek tarafında
    assert [yuzde(v) for v in (0.001, 0.034, 0.97, 0.995)] == ["%1'in altında", "%3", "%97", "%99'un üzerinde"]
    L = np.zeros(9)
    assert np.isclose(s4_of(L), np.log(8)) and s4_of(np.tile(L, (3, 1))).shape == (3,)
    x = np.linspace(-24, 30, 109)
    ref = {"x": x.tolist(), **{n: yogunluk(np.random.default_rng(0).normal(m, 4, 500), x, 1.0).tolist()
                               for n, m in (("gercek", -9), ("sahte", 12), ("buyuk_gercek", -1))}}
    gercekL, supheL = np.r_[9.0, np.zeros(8)], np.r_[0.0, 5, np.zeros(7)]
    for s, L4, wh, karar, uy in ((9.0, supheL, (1024, 1024), "sahte", "BUYUK"), (1.0, supheL, (500, 375), "sahte", "KIRPMA"),
                                 (-9.0, gercekL, (500, 375), "gerçek", "KAPSAM"), (-9.0, supheL, (300, 300), "emin değilim", "SUCLAMA_DEGIL"),
                                 (0.42, gercekL, (300, 300), "emin değilim", "SUCLAMA_DEGIL"),
                                 (-2.0, supheL, (4000, 3000), "emin değilim", "BUYUK_KARARSIZ")):
        k = kart_yap(s, L4, wh, e)
        assert json.loads(json.dumps(k)) == k and k["karar"] == karar
        assert {uy, "K2", "OLASILIK"} <= set(k["uyarilar"]) <= set(UYARI)
        assert ("BUYUK" in k["uyarilar"]) == (karar == "sahte" and min(wh) >= 1024)
        assert ("BUYUK_KARARSIZ" in k["uyarilar"]) == (karar == "emin değilim" and min(wh) >= 1024)
        assert ("SUPHE_ORANI" in k["uyarilar"]) == (k["neden"] == "g4" and min(wh) < 1024)
        m = metin(k)
        tum = " ".join([m["baslik"], *m["govde"], *m["uyarilar"], *(x for a in m["ayrinti"] for x in a)]).lower()
        assert k["p_metin"].lower() in tum and "{" not in tum
        assert not any(q in tum for q in ("sağ üst", "sol", "yüz ", "gölge", "kesinlikle", "dikkat etti"))    # yer adı, uydurma ayrıntı yok
        for tema in ("acik", "koyu"):
            svg = gosterge_svg(k, ref, e, tema)
            ET.fromstring(svg)
            assert ("stroke-dasharray=\"5 4\"" in svg) == k["goruntu"]["buyuk"]
    assert kart_yap(9.0, supheL, (300, 300), e)["aile"]["ad"] == "Midjourney"
