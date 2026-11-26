"""Değerlendirme ölçütleri ve sonuç tabloları (Makale Notları/kod_oturumu_kararlari.md, madde 2.6).

- Eşikten bağımsız: AUC, AP. Eşiğe bağlı: doğruluk, dengeli doğruluk, gerçek doğruluğu (TNR), sahte doğruluğu (TPR).
  Skor = başlığın logit'i; varsayılan eşik 0 (olasılık 0,5). Etiket: 1 = sahte, 0 = gerçek.
- Tek sınıflı alt kümede AUC, AP ve dengeli doğruluk yazılmaz (NaN); yalnızca o sınıfın doğruluğu [GF].
- Güven aralığı: sınıf içi (tabakalı) bootstrap, yüzdelik %95; sınıf sayıları her yeniden örneklemede korunur.
- Jeneratör tablosu zorunludur; havuz satırı yalnızca özettir. Ortalamalar hücrelerden hesaplanır, ağırlık türü
  satır adında yazılır. Eğitim jeneratörü (exclude) ortalamaya girmez [CS Tablo 2].
- Satır sırası jeneratör boyutuna göre: MJ 1024 | SD1.4, SD1.5, Wukong 512 | ADM, GLIDE, VQDM 256 | BigGAN 128 (2.7).
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import os
from threadpoolctl import threadpool_info
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import load_config

GEN_ORDER = ["midjourney", "sd14", "sd15", "wukong", "adm", "glide", "vqdm", "biggan"]
SD_FAMILY = ["sd14", "sd15", "wukong"]
METRIC_NAMES = ["auc", "ap", "balanced_acc", "real_acc", "fake_acc", "accuracy"]
CI_METRICS = ["auc", "balanced_acc", "real_acc", "fake_acc"]


def compute_metrics(y, s, threshold=0.0) -> dict:
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=np.float64)
    pred = s >= threshold                                # True = sahte
    g, f = y == 0, y == 1
    both = g.any() and f.any()
    d = {"n_real": int(g.sum()), "n_fake": int(f.sum()),
         "auc": roc_auc_score(y, s) if both else np.nan,
         "ap": average_precision_score(y, s) if both else np.nan,
         "real_acc": (~pred[g]).mean() if g.any() else np.nan,
         "fake_acc": pred[f].mean() if f.any() else np.nan,
         "accuracy": (pred == f).mean()}
    d["balanced_acc"] = (d["real_acc"] + d["fake_acc"]) / 2 if both else np.nan
    return d


def _auc_rows(y, S):
    """Her satır için AUC (Mann-Whitney, eşitliklerde ortalama sıra). y, S: [B, n].
    Sayılar float64: Windows'ta numpy 1.x tamsayıları 32 bit; ~46k × 46k'dan büyük kümelerde (resmî test havuzu)
    n1 · n0 taşıyor ve havuz satırının AUC GA'sı anlamsız çıkıyordu (26 Kasım düzeltmesi; raporlarda kullanılmamıştı)."""
    r = rankdata(S, axis=1)
    n1 = y.sum(1).astype(np.float64)
    n0 = y.shape[1] - n1
    return ((r * y).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def bootstrap(y, s, threshold=0.0, B=1000, seed=0, alpha=0.05) -> dict:
    """Tabakalı bootstrap ile CI_METRICS için (alt, üst) yüzdelik güven aralığı."""
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=np.float64)
    i0, i1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    if len(i0) == 0 or len(i1) == 0:
        return {}
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(i0, (B, len(i0))), rng.choice(i1, (B, len(i1)))], axis=1)
    Y, S = y[idx], s[idx]
    T = S >= threshold
    real_acc = (~T[:, : len(i0)]).mean(1)
    fake_acc = T[:, len(i0):].mean(1)
    dist = {"auc": _auc_rows(Y, S), "real_acc": real_acc, "fake_acc": fake_acc,
            "balanced_acc": (real_acc + fake_acc) / 2}
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {k: tuple(np.percentile(v, q)) for k, v in dist.items()}


def build_table(df, score="score", threshold=0.0, exclude=(), families=True, B=1000, seed=0) -> pd.DataFrame:
    """df: generator, label ve score sütunları. Jeneratör hücreleri + ortalama satırları + havuz satırı."""
    rows = []

    def _add_row(name, kind, d, ci=None):
        r = {"row": name, "kind": kind, **d}
        for k, (a, u) in (ci or {}).items():
            r[f"{k}_lower"], r[f"{k}_upper"] = a, u
        rows.append(r)

    gens = [g for g in GEN_ORDER if g in set(df["generator"])] + sorted(set(df["generator"]) - set(GEN_ORDER))
    cells = {}
    for g in gens:
        d = df[df["generator"] == g]
        cells[g] = compute_metrics(d["label"], d[score], threshold)
        _add_row(g, "cell" + (" (train)" if g in exclude else ""), cells[g],
                 bootstrap(d["label"], d[score], threshold, B, seed) if B else None)

    def _mean_of(name, selection):
        selection = [g for g in selection if g in cells and g not in exclude]
        if selection:
            _add_row(f"{name} ({len(selection)} generators, equal weight)", "mean",
                     {k: np.mean([cells[g][k] for g in selection]) for k in METRIC_NAMES})

    _mean_of("mean" + (" excl. train" if exclude else ""), gens)
    if families:
        _mean_of("SD family", SD_FAMILY)
        _mean_of("others", [g for g in gens if g not in SD_FAMILY])
    _add_row("pool (all images)", "pool", compute_metrics(df["label"], df[score], threshold),
             bootstrap(df["label"], df[score], threshold, B, seed) if B else None)
    return pd.DataFrame(rows)


def save_table(t: pd.DataFrame, name: str, card: dict, folder="first_lr") -> Path:
    """results/<folder>/<name>.csv ve deney kartı <name>.json."""
    target = load_config()["paths"]["results"] / folder
    target.mkdir(parents=True, exist_ok=True)
    t.to_csv(target / f"{name}.csv", index=False)
    card = {**card, "metric_note": "skor = logit, eşik 0; GA = tabakalı bootstrap %95",
            "threads": {"env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                        "blas": sorted({(i["internal_api"], i["num_threads"]) for i in threadpool_info()})},
            "date": datetime.now().isoformat(timespec="seconds")}
    (target / f"{name}.json").write_text(json.dumps(card, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return target / f"{name}.csv"
