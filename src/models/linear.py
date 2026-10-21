"""Hafif başlık: StandardScaler + lojistik regresyon (L-BFGS), C taraması [CL Ek A.3].

- Ölçekleyici yalnızca fit'ten öğrenilir. Ara katmanlarda birkaç kanal çok büyük değer taşıdığından zorunlu [D3 A.2].
- C dev'de seçilir: önce kaba ızgara (10^-6 … 10^2, onlukta 1), sonra en iyi değerin ±1 onluğunda ince ızgara
  (onlukta 8 adım). Eşitlikte daha küçük C (daha güçlü düzenlileştirme) seçilir.
- Dev hiçbir zaman fit'e katılmaz (G7 kalibrasyonu dev'i kullanacak). G1'de dev yalnızca eğitim jeneratörünün dev'i
  olmalı; bunu çağıran taraf belirler.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

COARSE_GRID = np.logspace(-6, 2, 9)


@dataclass
class Head:
    scaler: StandardScaler
    lr: LogisticRegression
    C: float
    sweep: pd.DataFrame = field(repr=False)

    def score(self, X) -> np.ndarray:
        """Logit (karar fonksiyonu); eşik 0 = olasılık 0,5."""
        return self.lr.decision_function(self.scaler.transform(np.asarray(X, dtype=np.float32)))


def _score(y, s, metric):
    if metric == "auc":
        return roc_auc_score(y, s)
    return -log_loss(y, 1 / (1 + np.exp(-s)))           # büyük = iyi


def fit_head(X_fit, y_fit, X_dev, y_dev, metric="auc", coarse=COARSE_GRID, fine=8, max_iter=1000, seed=0) -> Head:
    X32 = np.asarray(X_fit, dtype=np.float32)
    scaler = StandardScaler().fit(X32)
    # L-BFGS float64 ister; bir kez çevrilir, yoksa sklearn her fit'te yeni kopya ayırır.
    # Parça parça çevrilir: tam boy float32 ara kopya oluşmaz (282k × 3072'de 3,5 GB); sonuç bit bit aynı.
    Xf = np.empty(X32.shape, dtype=np.float64)
    for i in range(0, len(X32), 16384):
        Xf[i:i + 16384] = scaler.transform(X32[i:i + 16384])
    del X32
    Xd = scaler.transform(np.asarray(X_dev, dtype=np.float32)).astype(np.float64)
    lr = LogisticRegression(max_iter=max_iter, warm_start=True, random_state=seed)
    results = {}

    def _try(Cs):
        for C in sorted(set(Cs) - set(results)):         # artan C + warm start: her çözüm bir öncekinden başlar
            lr.set_params(C=C).fit(Xf, y_fit)
            results[C] = (_score(y_dev, lr.decision_function(Xd), metric), int(lr.n_iter_[0]))

    _try(list(coarse))
    best = max(results, key=lambda c: (round(results[c][0], 6), -c))
    if fine:
        _try(list(10 ** np.arange(np.log10(best) - 1, np.log10(best) + 1 + 1e-9, 1 / fine)))
    best = max(results, key=lambda c: (round(results[c][0], 6), -c))

    final = LogisticRegression(C=best, max_iter=max_iter, random_state=seed).fit(Xf, y_fit)
    sweep = pd.DataFrame([{"C": c, metric: p, "iter": i} for c, (p, i) in sorted(results.items())])
    if (sweep["iter"] >= max_iter).any():
        print(f"uyarı: {int((sweep['iter'] >= max_iter).sum())} C değerinde yakınsama sınırına ulaşıldı")
    return Head(scaler, final, best, sweep)
