"""Gerçek fotoğrafların eğitim ağırlığını artırma denemesi (docs/w3i_expectations.md).

Yalnız kayıtlı özellikler ve geliştirme verisi kullanılır; test açılmaz, model kaydedilmez.
Eşik üç gerçek kaynağa eşit pay verir: Qwen kalibrasyon eşleri, Reddit ve OpenFake.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SEEDS = (0, 1, 2)
GENIMAGE_ROWS, EXTRA_ROWS = 64_000, 20_317   # eski eğitim tablosunun bir kopyasındaki satırlar
AI_SHARES = (.325, .325, .35)                # GenImage, eski ek kaynaklar, Qwen (R3)
ARMS = {                                     # gerçek sınıfının payı, gerçeklerde kaynak payları
    "r3": (.5, (.325, .325, .35)),
    "real60": (.6, (.325, .325, .35)),
    "real70": (.7, (.325, .325, .35)),
    "extra60": (.5, (.2, .6, .2)),
    "real60_extra60": (.6, (.2, .6, .2)),
}


def arm_weights(base, labels, groups, real_share, real_sources):
    """Her (sınıf, kaynak) grubunun toplam ağırlığını istenen paya getirir; grup içi oranlar korunur."""
    weights = np.zeros(len(labels))
    for label, class_share, shares in ((0, real_share, real_sources), (1, 1 - real_share, AI_SHARES)):
        for group, share in enumerate(shares):
            rows = (groups == group) & (labels == label)
            weights[rows] = base[rows] * class_share * share / base[rows].sum()
    assert np.isclose(weights.sum(), 1)
    return weights / weights.mean()


def balanced_threshold(sources, target):
    """Kaynakların ortalama yanlış alarmını hedefin altında tutan en düşük eşik."""
    scores = np.concatenate(sources)
    share = np.concatenate([np.full(len(s), 1 / len(sources) / len(s)) for s in sources])
    order = np.argsort(-scores)
    first_outside = np.searchsorted(np.cumsum(share[order]), target, side="right")
    return np.nextafter(scores[order][first_outside], np.inf)


class DevSet:
    """Geliştirme satırları ve ölçüler. Reddit/OpenFake gerçekleri eşik ve ölçüm için ikiye bölünür."""

    def __init__(self, repo, qwen_rows):
        self.qwen = qwen_rows
        self.reddit_y = pd.read_csv(repo / "results/g3w/reddit_dev.csv").y.to_numpy()
        openfake = pd.read_csv(repo / "results/g3w/openfake_dev.csv")
        openfake = openfake[openfake.model.ne("tiny-random-sana")]
        phones = pd.read_csv(repo / "results/g3w/fodb_dev.csv")
        phones = phones[phones.source.eq("fodb_orig")]
        self.photo_y = np.r_[openfake.y, phones.y]
        self.genimage_y = pd.read_csv(repo / "configs/splits/v2_val_sel.csv").label.to_numpy()
        self.calibration_real = (qwen_rows.split.eq("calibration") & qwen_rows.y.eq(0)).to_numpy()
        self.select_real = (qwen_rows.split.eq("select") & qwen_rows.y.eq(0)).to_numpy()
        self.select_ai = (qwen_rows.split.eq("select") & qwen_rows.y.eq(1)).to_numpy()
        self.reddit_real = np.flatnonzero(self.reddit_y == 0)
        self.openfake_real = np.flatnonzero(self.photo_y[:len(openfake)] == 0)
        rng = np.random.default_rng(42)
        self.reddit_half = rng.permutation(len(self.reddit_real)) % 2
        self.openfake_half = rng.permutation(len(self.openfake_real)) % 2

    def metrics(self, scores, target):
        qwen, old = scores["qwen"], scores
        reddit, openfake = old["reddit"][self.reddit_real], old["photos"][self.openfake_real]
        rows = []
        for half in (0, 1):
            limit = balanced_threshold([qwen[self.calibration_real], reddit[self.reddit_half == half],
                                        openfake[self.openfake_half == half]], target)
            caught = pd.Series(qwen[self.select_ai] >= limit)
            by_model = caught.groupby(self.qwen.model[self.select_ai].to_numpy()).mean()
            rows.append(dict(
                qwen_recall=by_model.mean(), worst_model_recall=by_model.min(),
                reddit_recall=(old["reddit"][self.reddit_y == 1] >= limit).mean(),
                openfake_recall=(old["photos"][self.photo_y == 1] >= limit).mean(),
                genimage_recall=(old["val"][self.genimage_y == 1] >= limit).mean(),
                qwen_fpr=(qwen[self.select_real] >= limit).mean(),
                reddit_fpr=(reddit[self.reddit_half != half] >= limit).mean(),
                openfake_fpr=(openfake[self.openfake_half != half] >= limit).mean(),
                genimage_fpr=(old["val"][self.genimage_y == 0] >= limit).mean()))
        result = pd.DataFrame(rows).mean().to_dict()
        result.update(reddit_auc=roc_auc_score(self.reddit_y, old["reddit"]),
                      openfake_auc=roc_auc_score(self.photo_y, old["photos"]),
                      genimage_auc=roc_auc_score(self.genimage_y, old["val"]))
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("results/g3w3/w3i_prep"))
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path[:0] = [str(repo), str(repo / "experiments/g3w3")]
    from experiments.g3w import common
    from experiments.g3w.train_mlp_arms import EPOCHS_FILE, MLP
    from src.models.logistic import standardize_inplace
    from src.models.mlp import fit_mlp, load_ensemble, mlp_scores
    import w3f_train
    import w3h_weights

    features, labels, old_weights, new_labels, mean, std = w3h_weights.load_training_data(repo, standardize_inplace)
    base = w3h_weights.build_weights(old_weights, new_labels, AI_SHARES[2])
    groups = np.full(len(labels), 2)
    position = np.arange(len(old_weights)) % (GENIMAGE_ROWS + EXTRA_ROWS)
    groups[:len(old_weights)] = np.where(position < GENIMAGE_ROWS, 0, 1)

    qwen_x, qwen_rows = w3f_train.read_clean(repo / "features/g3w3/w3f/D1", repo / "results/g3w3/w3f/w3f_dev_D1.csv")
    old_dev, dev = common.load_dev(), DevSet(repo, qwen_rows)
    epochs, records = json.loads(EPOCHS_FILE.read_text()), []

    def record(arm, seed, score):
        scores = {"qwen": np.asarray(score(qwen_x)), **{k: np.asarray(v) for k, v in old_dev.score(score).items()}}
        for target in (.05, .03):
            records.append(dict(arm=arm, seed=seed, target_fpr=target, **dev.metrics(scores, target)))

    record("g3w2", -1, load_ensemble(repo / "results/g3w/params_g3w2.npz", device="cuda"))
    for arm, (real_share, real_sources) in ARMS.items():
        weights = arm_weights(base, labels, groups, real_share, real_sources)
        for seed in SEEDS:
            net = fit_mlp(features, labels, weights, seed=seed, epochs=epochs, **MLP)
            record(arm, seed, lambda x: mlp_scores(net, x, mean, std))
        print(arm, "bitti", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(records)
    table.to_csv(args.out / "real_weight_metrics.csv", index=False)
    summary = table.drop(columns="seed").groupby(["target_fpr", "arm"], sort=False).mean()
    summary.to_csv(args.out / "real_weight_summary.csv")
    print((summary * 100).round(2).to_string())


if __name__ == "__main__":
    main()
