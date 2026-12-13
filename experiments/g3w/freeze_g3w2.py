"""G3-W2'nin karar sınırları ve olasılık gösterimi (§8.38). Yalnız geliştirme verisi; sonucu zones_g3w2.json'a yazar.

    python -I experiments/g3w/freeze_g3w2.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from experiments.g3w.choose_zones import print_table  # noqa: E402
from src.models.mlp import load_ensemble  # noqa: E402

FALSE_ALARM, MISS = .03, .03        # Reddit gerçeklerinin %3'ü üst sınırı, durağan YZ'nin %3'ü alt sınırı aşar
BOOTSTRAP = 2000


def limits(real, still):
    return float(np.quantile(still, MISS)), float(np.quantile(real, 1 - FALSE_ALARM))


def main():
    output = E.RESULTS / "zones_g3w2.json"
    if output.exists():
        raise FileExistsError(f"{output} zaten mevcut. Kayıtlı eşikler korunuyor.")
    dev, params = E.load_dev(), E.RESULTS / "params_g3w2.npz"
    scores = dev.score(load_ensemble(params))
    real, still = scores["reddit"][dev.real], scores["reddit"][dev.still]
    lower, upper = limits(real, still)
    if not lower < upper:
        raise ValueError("Alt eşik üst eşikten küçük olmalı.")
    rng = np.random.default_rng(42)
    boot = np.array([limits(rng.choice(real, len(real)), rng.choice(still, len(still))) for _ in range(BOOTSTRAP)])
    for name, x in zip(("a", "b"), boot.T):
        print(f"{name} önyükleme %95 GA: [{np.quantile(x, .025):.2f}; {np.quantile(x, .975):.2f}]")
    print_table("G3-W2", dev, scores, lower, upper)

    x, y = np.r_[real, still][:, None], np.r_[np.zeros(len(real)), np.ones(len(still))]
    fit = LogisticRegression(C=1e6, class_weight="balanced").fit(x, y)
    zones = dict(model=params.name, sha256=hashlib.sha256(params.read_bytes()).hexdigest(), lower=lower, upper=upper,
                 rule="s >= upper: yapay zekâ; s <= lower: gerçek; arası kararsız; G4 kullanılmaz",
                 probability=dict(slope=float(fit.coef_[0, 0]), intercept=float(fit.intercept_[0])),
                 source=f"Reddit geliştirme: b gerçeklerin %{100 * (1 - FALSE_ALARM):.0f}, a durağan YZ'nin "
                        f"%{100 * MISS:.0f} yüzdeliği", date=str(datetime.date.today()))
    with output.open("x", encoding="utf-8") as stream:
        json.dump(zones, stream, ensure_ascii=False, indent=1)
    print(json.dumps(zones, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
