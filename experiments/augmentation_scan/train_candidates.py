"""Eğitim artırması adayları (§8.34 B). 8 kat: kat k'de üretken model k ve OpenFake'in k. parçası dışarıda.

    python -I experiments/augmentation_scan/train_candidates.py baseline crop rot90 mix_crop+rot90
Ortam değişkenleri: HEAD (linear | mlp), C (varsayılan 0.003), WEIGHT (OpenFake ağırlığı, 4), SUFFIX (çıktı eki)
"baseline2" boş kontroldür: temelin başka tohumlarla tekrarı (yalnız mlp).
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = os.environ.get("NT", "5")
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from experiments.augmentation_scan.common import FOLDS, GENERATORS, KEYS, MAIN_FEATURES, load, score_file  # noqa: E402

C = float(os.environ.get("C", "0.003"))
OPENFAKE_WEIGHT = float(os.environ.get("WEIGHT", "4"))
HEAD = os.environ.get("HEAD", "linear")
MLP_OPTIONS = dict(hidden=256, epochs=12, lr=1e-3, weight_decay=.1, batch=512)
SEEDS, CONTROL_SEEDS = (0, 1, 2), (10, 11, 12)


class Data:
    def __init__(self):
        self.fit_X, self.names, self.fit = load("genimage_fit", "train")
        self.of_X, of_names, of_rows = load("openfake_dev", "train")
        self.eval1, self.conditions, rows1 = load("genimage_dev", "conditions")
        self.eval2, _, rows2 = load("openfake_dev", "conditions")
        self.eval1, self.eval2 = np.array(self.eval1), np.array(self.eval2)     # bellekte: kat × koşul kez okunuyor
        assert self.names == of_names and (of_rows.path == rows2.path).all()
        rows = pd.read_csv(MAIN_FEATURES / "clean" / "fit" / "rows.csv").reset_index().set_index("path")["index"]
        ix = rows.loc[self.fit.path].values
        self.fit_clean = np.concatenate(
            [np.load(MAIN_FEATURES / "clean" / "fit" / f"{k}.npy", mmap_mode="r")[ix] for k in KEYS], 1)
        self.y1, self.y2, self.fit_y = rows1.label.values, rows2.label.values, self.fit.label.values
        self.fold = np.zeros(len(rows2), int)
        rng = np.random.default_rng(42)
        for label in (0, 1):
            i = np.where(self.y2 == label)[0]
            self.fold[rng.permutation(i)] = np.arange(len(i)) % FOLDS

    def view(self, name):
        """(GenImage eğitim, OpenFake) özellikleri."""
        if name == "clean":
            return self.fit_clean, self.eval2[:, 0]
        j = self.names.index(name)
        return self.fit_X[:, j], self.of_X[:, j]

    def mix(self, names):
        """Görüntü başına rastgele bir görünüm."""
        out = []
        for part, seed, n in ((0, 7, len(self.fit)), (1, 8, len(self.y2))):
            pick, X = np.random.default_rng(seed).integers(len(names), size=n), np.empty((n, 3072), np.float16)
            for q, name in enumerate(names):
                X[pick == q] = self.view(name)[part][pick == q]
            out.append(X)
        return out

    def candidate(self, name):
        if name in ("baseline", "baseline2"):
            return self.view("jpeg_only") if HEAD == "mlp" else None    # mlp'de adım sayısı adaylarla eşit olsun
        return self.mix(name.removeprefix("mix_").split("+")) if name.startswith("mix_") else self.view(name)


def train_linear(X, y, weight, mean, std):
    lr = LogisticRegression(C=C, max_iter=600, tol=1e-4).fit((X - mean) / std, y, sample_weight=weight)
    w, b = (lr.coef_[0] / std).astype(np.float32), float(lr.intercept_[0] - (lr.coef_[0] / std) @ mean)
    return lambda Z: np.asarray(Z, np.float32) @ w + b


def train_mlp(X, y, weight, mean, std, seeds):
    from src.models.mlp import fit_mlp, mlp_scores
    X = (X - mean) / std
    nets = [fit_mlp(X, y, weight / weight.mean(), seed=seed, **MLP_OPTIONS) for seed in seeds]
    return lambda Z: np.mean([mlp_scores(net, Z, mean, std) for net in nets], 0)


def run(name, data):
    start, base, extra = time.time(), data.view("jpeg_only"), data.candidate(name)
    s1 = np.full((len(data.y1), len(data.conditions), FOLDS), np.nan, np.float32)
    s2 = np.full((len(data.y2), len(data.conditions)), np.nan, np.float32)
    for k, gen in enumerate(GENERATORS):
        a, c = (data.fit.generator != gen).values, data.fold != k
        blocks = [(base[0][a], data.fit_y[a], 1.), (base[1][c], data.y2[c], OPENFAKE_WEIGHT)]
        if extra is not None:       # satır sayısı iki katına çıkar ama toplam ağırlık aynı: C karşılaştırılabilir
            blocks = [(x, y, w / 2) for x, y, w in blocks]
            blocks += [(extra[0][a], data.fit_y[a], .5), (extra[1][c], data.y2[c], OPENFAKE_WEIGHT / 2)]
        blocks = [b for b in blocks if b[2] > 0]
        X = np.concatenate([np.asarray(x, np.float32) for x, _, _ in blocks])
        y = np.concatenate([y for _, y, _ in blocks])
        weight = np.concatenate([np.full(len(y), w) for _, y, w in blocks])
        mean, std = X.mean(0), X.std(0) + 1e-8
        if HEAD == "mlp":
            score = train_mlp(X, y, weight, mean, std, CONTROL_SEEDS if name == "baseline2" else SEEDS)
        else:
            score = train_linear(X, y, weight, mean, std)
        held = data.fold == k
        for j in range(len(data.conditions)):
            s1[:, j, k] = score(data.eval1[:, j])
            s2[held, j] = score(data.eval2[held, j])
    np.savez_compressed(score_file(name), genimage=s1, openfake=s2, fold=data.fold)
    print(f"{name} bitti, {time.time() - start:.0f} sn", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    scan_data = Data()
    for candidate in sys.argv[1:]:
        run(candidate, scan_data)
