"""Genelleme protokolleri: tek kaynak (G1 ön bakışı) ve jeneratör dışarıda bırakma (LOGO).

- tek_kaynak: fit yalnızca kaynak jeneratörden; C yalnızca kaynağın dev'inde seçilir [CS kuralı]; skor tüm dev'de.
- logo: her jeneratör sırayla dışarıda bırakılır; kalan jeneratörlerin fit'iyle eğitilir, C kalanların dev'inde
  seçilir, dışarıdaki jeneratörün dev'inde ölçülür.
- Katman/havuzlama seçimi çok kaynaklı dev'de yapılmaz (dağılım içi skor genellemeyle ters ilişkili çıktı);
  vekil ölçüt çapraz tek kaynak matrisidir (kod_oturumu_kararlari.md §6.2).
- birlestir: anahtarları yan yana ekler (ör. "L24_cls+L24_avg"); her kanal StandardScaler'dan geçtiği için bloklara
  ayrıca ağırlık gerekmez. float16 kalır; float64'e egit içinde bir kez çevrilir.
"""
import numpy as np
import pandas as pd

from src.eval.metrics import GEN_ORDER, compute_metrics
from src.models.linear import fit_head

FIELDS = ["n_real", "n_fake", "auc", "ap", "balanced_acc", "real_acc", "fake_acc"]


def concat_keys(X: dict, name: str) -> np.ndarray:
    """ad: tek anahtar ya da '+' ile birleştirilmiş anahtarlar ("L18_avg+L24_cls")."""
    parts = name.split("+")
    if len(parts) == 1:
        return X[name]
    return np.concatenate([np.asarray(X[a]) for a in parts], axis=1)


def generator_table(sd: pd.DataFrame, s: np.ndarray, threshold=0.0, **extra) -> pd.DataFrame:
    """Jeneratör başına ölçütler (bootstrap'sız, hızlı). sd: generator ve label sütunları."""
    y = sd["label"].values
    gens = [g for g in GEN_ORDER if g in set(sd["generator"])]
    rows = []
    for g in gens:
        m = (sd["generator"] == g).values
        d = compute_metrics(y[m], s[m], threshold)
        rows.append({**extra, "generator": g, **{k: d[k] for k in FIELDS}})
    return pd.DataFrame(rows)


def single_source(X, sf, Xd, sd, source="sd14", **fit_kw):
    """(başlık, tüm dev skorları). X, Xd: [N, D] dizi; sf, sd: rows.csv tabloları."""
    mf, md = (sf["generator"] == source).values, (sd["generator"] == source).values
    b = fit_head(np.asarray(X[mf]), sf["label"].values[mf], np.asarray(Xd[md]), sd["label"].values[md], **fit_kw)
    return b, b.score(Xd)


def leave_one_out(X, sf, Xd, sd, gens=GEN_ORDER, **fit_kw) -> pd.DataFrame:
    """Her satır bir kat: dışarıdaki jeneratörün dev ölçütleri ve seçilen C."""
    rows = []
    for g in gens:
        mf, md = (sf["generator"] != g).values, (sd["generator"] != g).values
        b = fit_head(np.asarray(X[mf]), sf["label"].values[mf], np.asarray(Xd[md]), sd["label"].values[md], **fit_kw)
        d = compute_metrics(sd["label"].values[~md], b.score(np.asarray(Xd[~md])))
        rows.append({"held_out": g, "C": b.C, **{k: d[k] for k in FIELDS}})
    return pd.DataFrame(rows)
