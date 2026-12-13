"""G3-W eğitim kolları (§8.35): GenImage 64 bin + yeni veri, φ × C taraması; seçim geliştirme ölçütü M ile.

    python -I experiments/g3w/train_arms.py A1 A2 A3 A4
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001  (iş parçacığı ayarı numpy'den önce)
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from src.models.logistic import standardize_inplace  # noqa: E402

PHIS = (.10, .25, .50)
CS = (.01, .03, .1)


def train_arm(arm, dev, min_val_auc):
    copies = E.load_arm(arm)
    n = len(copies[0].genimage_y)
    X, y, _ = E.stack(copies, PHIS[0])
    mean, std = standardize_inplace(X)
    best = None
    for phi in PHIS:
        weight = E.stack_weights(copies, phi, n)
        for C in CS:
            lr = LogisticRegression(C=C, max_iter=500, tol=1e-4).fit(X, y, sample_weight=weight)
            w = lr.coef_[0].astype(np.float64) / std
            b = float(lr.intercept_[0]) - w @ mean
            result = E.evaluate(dev, dev.score_linear(w, b))
            allowed = result["val"] >= min_val_auc
            E.print_result(f"{arm} φ={phi} C={C}{'' if allowed else ' (koruma dışı)'}", result)
            if allowed and (best is None or result["M"] > best["result"]["M"]):
                best = dict(result=result, w=w, b=b, phi=phi, C=C)
    if best is None:
        print(f"{arm}: koruma ölçütünü geçen ayar yok")
        return
    np.savez(E.RESULTS / f"arm_{arm}.npz", **{k: best[k] for k in ("w", "b", "phi", "C")})
    E.print_result(f"** {arm} seçilen φ={best['phi']} C={best['C']}", best["result"])


def main(arms):
    sys.stdout.reconfigure(encoding="utf-8")
    dev = E.load_dev()
    g3 = E.g3_result(dev)
    E.print_result("A0 (G3)", g3)
    for arm in arms:
        train_arm(arm, dev, g3["val"] - E.MAX_VAL_LOSS)


if __name__ == "__main__":
    main(sys.argv[1:])
