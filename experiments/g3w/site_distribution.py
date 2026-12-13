"""Rapordaki puan göstergesi (src/explain/card.py gauge_svg) için G3-W2 skor yoğunlukları (§8.43). Site 12 Aralık'tan beri
bunun yerine olasılık ölçeğini gösterir (§8.45). Yalnız geliştirme verisi (sınav kümeleri değil).

    python -I experiments/g3w/site_distribution.py

Gerçek: Reddit-dev gerçek + OpenFake-dev gerçek + FODB-dev telefon fotoğrafları (düz okunmuş).
Yapay zekâ: Reddit-dev durağan görüntüler + OpenFake-dev yapay zekâ (video kareleri alınmaz; site fotoğraf inceler).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001
import json  # noqa: E402

import numpy as np  # noqa: E402

from src.explain.card import density  # noqa: E402
from src.models.mlp import load_ensemble  # noqa: E402

OUT = E.RESULTS.parent / "card" / "score_distribution_g3w2.json"
GRID = np.arange(-24.0, 48.01, 0.5)
BANDWIDTH = 1.0


def scores(score, name, view):
    X, views, rows = E.load_set(name)
    return score(np.asarray(X[:, views.index(view)], np.float32)), rows


def main():
    score = load_ensemble(E.RESULTS / "params_g3w2.npz")
    reddit, r = scores(score, "reddit_dev", "raw")
    openfake, o = scores(score, "openfake_dev", "raw")
    fodb, _ = scores(score, "fodb_dev", "upright")
    real = np.r_[reddit[(r.source == "reddit_real").values], openfake[(o.y == 0).values], fodb]
    ai = np.r_[reddit[(r.source == "reddit_still").values], openfake[(o.y == 1).values]]
    out = {"description": "G3-W2 skor yoğunlukları (geliştirme verisi): gerçek = Reddit-dev gerçek + OpenFake-dev gerçek + "
                          "FODB-dev telefon; yapay zekâ = Reddit-dev durağan + OpenFake-dev",
           "n": {"real": int(len(real)), "ai": int(len(ai))}, "x": GRID.tolist(),
           "real": density(real, GRID, BANDWIDTH).round(6).tolist(), "ai": density(ai, GRID, BANDWIDTH).round(6).tolist()}
    OUT.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{OUT.name}: gerçek {len(real)}, yapay zekâ {len(ai)}; gerçeklerin %{100 * (real < GRID[0]).mean():.1f}'i, "
          f"yapay zekânın %{100 * (ai > GRID[-1]).mean():.1f}'i ızgaranın dışında")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
