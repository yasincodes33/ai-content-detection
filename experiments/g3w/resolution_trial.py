"""Çözünürlük denemesi (yalnız geliştirme): 256 px girdi yerine 512 px kullanmak işe yarıyor mu?

Üç girdi aynı eğitim görüntüleriyle (GenImage 8 bin + yeni veri, JPEG kopyası) karşılaştırılır:
rc256 (bugünkü hat), rc512 (kısa kenar 512'ye küçültülür), cc512 (küçültmeden ortadan 512 piksel kesilir).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.models.logistic import fit_logistic, standardize_inplace  # noqa: E402
from src.models.mlp import fit_mlp, mlp_scores  # noqa: E402

FEATURES_512 = E.FEATURES.with_name("g3w_512")
CS = (.003, .01, .03)
MLP_SEEDS = (0, 1, 2)


def load_512(name, view):
    X = np.load(FEATURES_512 / f"{name}.npy", mmap_mode="r")
    views = json.loads((FEATURES_512 / f"{name}.json").read_text(encoding="utf-8"))["views"]
    return np.asarray(X[:, views.index(view)], np.float32)


def train_parts(mode, rows):
    if mode == "rc256":
        X, views, _, _, _ = E.load_new_data()
        return E.MainFeatures("jpeg_only/train_v2")[rows.ix.values], np.asarray(X[:, views.index("jpeg")])
    view = f"{mode[:2]}_jpeg"
    new = np.concatenate([load_512("openfake_train", view), load_512("fodb_train", view)])
    return load_512("genimage_8k", view), new


def dev_parts(mode):
    def load(name, view_256):
        if mode == "rc256":
            X, views, _ = E.load_set(name)
            return np.asarray(X[:, views.index(view_256)], np.float32)
        return load_512(name, f"{mode[:2]}_upright")

    openfake = pd.read_csv(E.RESULTS / "openfake_dev.csv")
    fodb = pd.read_csv(E.RESULTS / "fodb_dev.csv")
    photos = np.concatenate([load("openfake_dev", "raw")[(openfake.model != E.BROKEN_MODEL).values],
                             load("fodb_dev", "upright")[(fodb.source == "fodb_orig").values]])
    return load("reddit_dev", "raw"), photos, load("val_4k", "raw")


def report(name, dev, scores):
    E.print_result(name, E.evaluate(dev, scores))
    for fa in (.1, .05):
        still, video = (E.catch_rate(scores["reddit"], m, dev.real, fa) for m in (dev.still, dev.video))
        print(f"   yanlış alarm %{100 * fa:.0f}: duran %{100 * still:.0f}, video %{100 * video:.0f}", flush=True)
    return E.evaluate(dev, scores)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = pd.read_csv(E.RESULTS / "genimage_8k.csv")
    _, _, new_y, new_source, keep = E.load_new_data()
    dev, best = E.load_dev(), {}
    dev.val_y = pd.read_csv(E.RESULTS / "val_4k.csv").y.values
    weight = np.r_[np.full(len(rows), 1 - E.PHI), E.new_data_weights(new_y[keep], new_source[keep], E.PHI, len(rows))]
    y = np.r_[rows.y.values, new_y[keep]]
    for mode in ("rc256", "rc512", "cc512"):
        genimage, new = train_parts(mode, rows)
        X = np.concatenate([np.asarray(genimage, np.float32), np.asarray(new, np.float32)[keep]])
        mean, std = standardize_inplace(X)
        dev.reddit, dev.photos, dev.val = dev_parts(mode)
        for C in CS:
            coef, intercept, _, _ = fit_logistic(X, y, weight, C)
            w = coef / std
            result = report(f"{mode} doğrusal C={C}", dev, dev.score_linear(w, intercept - w @ mean))
            if mode not in best or result["M"] > best[mode]["M"]:
                best[mode] = result
        runs = []
        for seed in MLP_SEEDS:
            net = fit_mlp(X, y, weight / weight.mean(), hidden=256, seed=seed, epochs=12, lr=1e-3, weight_decay=.1)
            runs.append(dev.score(lambda Z: mlp_scores(net, Z, mean, std)))
        best[f"{mode} MLP"] = report(f"{mode} MLP", dev, {k: np.mean([r[k] for r in runs], 0) for k in runs[0]})
    for suffix in ("", " MLP"):
        for mode in ("rc512", "cc512"):
            diff = E.paired_difference(best[mode + suffix], best["rc256" + suffix])
            print(f"{mode}{suffix} − rc256{suffix}: ΔM {E.ci_text(*diff)}")


if __name__ == "__main__":
    main()
