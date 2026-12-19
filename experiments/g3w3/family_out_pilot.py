"""Üretici ailesini eğitimden çıkarma denemesi (docs/w3i_expectations.md).

Aile hem Qwen'den hem eski ek kaynaklardan çıkarılır, sonra yalnız o ailede yakalama ölçülür.
Yalnız kayıtlı özellikler ve geliştirme verisi kullanılır; test açılmaz, model kaydedilmez.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SEEDS = (0, 1, 2)
GENIMAGE_ROWS, TARGET_FPR = 64_000, .05
GENIMAGE, EXTRA, QWEN = 0, 1, 2
SHARES_WITHOUT_QWEN, SHARES_WITH_QWEN = (.5, .5, 0.), (.325, .325, .35)
QWEN_FAMILIES = {
    "OpenAI": ("GPT-Image-1", "GPT-Image-1.5", "gpt-image-2"),
    "Google": ("nano-banana-2.0", "nano-banana-pro", "Imagen-4.0", "Imagen-4.0-Ultra"),
    "ByteDance": ("Seedream-4.0", "Seedream-4.5", "Seedream-5.0"),
    "Alibaba": ("Qwen-Image", "Qwen-Image-2512", "Qwen-Image-2.0-pro"),
    "BlackForestLabs": ("FLUX.2-pro", "FLUX.2_max"),
    "Zhipu": ("GLM-Image",),
    "Kuaishou": ("kling_v2_1",),
    "Tencent": ("HunyuanImage-3.0",),
}
# Eski kaynaklardaki model adları; FLUX üzerine kurulu topluluk modelleri de aileden sayılır.
OLD_NAME_PATTERNS = {
    "OpenAI": r"gpt.?image|dall-?e",
    "Google": r"imagen|nano.?banana",
    "ByteDance": r"seedream|seededit",
    "Alibaba": r"qwen",
    "BlackForestLabs": r"flux|mystic|chroma|amateur-?photography|amateursnapshot",
    "Zhipu": r"glm|cogview",
    "Kuaishou": r"kling|kolors",
    "Tencent": r"hunyuan",
}


def old_extra_models(repo):
    """Eski ek kaynakların üretici adları, eğitim tablosundaki satır sırasıyla (train_mlp_arms ile aynı eleme)."""
    results, features = repo / "results/g3w", repo / "features/g3w"
    first_exclusion = set(json.loads((results / "excluded_keys.json").read_text(encoding="utf-8")))
    later_exclusion = set(json.loads((results / "excluded_keys_g3w2.json").read_text(encoding="utf-8")))
    parts = []
    for name in ("openfake_train", "fodb_train", "modern_train", "phone_train", "reddit_train"):
        rows = pd.read_csv(results / f"{name}.csv")
        if name in ("openfake_train", "fodb_train"):
            keep = ~rows.key.isin(first_exclusion).to_numpy()
        else:
            readable = np.asarray(np.load(features / f"{name}.npy", mmap_mode="r")[:, 0] != 0).any(1)
            keep = readable & ~rows.key.isin(later_exclusion).to_numpy()
        rows["model"] = rows.get("model", pd.Series("", index=rows.index)).fillna("")
        parts.append(rows.loc[keep, ["y", "model"]])
    return pd.concat(parts, ignore_index=True)


def balanced_weights(labels, groups, base, shares):
    """Her kaynak payını iki sınıfa eşit böler; grup içindeki eski oranları (FODB iki kat) korur."""
    weights = np.zeros(len(labels))
    for group, share in enumerate(shares):
        for label in (0, 1):
            rows = (groups == group) & (labels == label)
            if share:
                weights[rows] = base[rows] * share / 2 / base[rows].sum()
    assert np.isclose(weights.sum(), 1)
    return weights / weights.mean()


def family_table(arm, seed, scores, threshold, dev):
    """Seçim bölümünde aile başına yakalama ve aynı bölümün gerçeklerine karşı AUC."""
    qwen, rows = scores["qwen"], dev.qwen
    real = qwen[dev.select_real]
    for family, models in QWEN_FAMILIES.items():
        member = dev.select_ai & rows.model.isin(models).to_numpy()
        yield dict(arm=arm, seed=seed, family=family, recall=(qwen[member] >= threshold).mean(),
                   auc=roc_auc_score(np.r_[np.ones(member.sum()), np.zeros(len(real))], np.r_[qwen[member], real]))


def family_recall(hits, families, prompts, chosen):
    """Seçilen istemlerde (tekrarlı olabilir) ailelerin eşit ağırlıklı ortalama yakalaması."""
    counts = np.bincount(chosen, minlength=prompts.max() + 1)[prompts]
    return np.mean([np.average(hits[families == f], weights=counts[families == f]) for f in QWEN_FAMILIES])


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
    from real_weight_pilot import DevSet, balanced_threshold

    features, labels, old_weights, new_labels, mean, std = w3h_weights.load_training_data(repo, standardize_inplace)
    base = w3h_weights.build_weights(old_weights, new_labels, SHARES_WITH_QWEN[QWEN])
    extra = old_extra_models(repo)
    copy_rows = GENIMAGE_ROWS + len(extra)
    assert len(old_weights) == 2 * copy_rows
    for start in (GENIMAGE_ROWS, copy_rows + GENIMAGE_ROWS):     # satır sırası gerçekten aynı mı?
        assert (labels[start:start + len(extra)] == extra.y.to_numpy()).all()
    old_models = np.r_[np.full(GENIMAGE_ROWS, "", object), extra.model.to_numpy(object)]
    qwen_models = np.repeat(pd.read_csv(repo / "results/g3w3/w3f/w3f_train_M2.csv").model.to_numpy(object), 2)
    models = np.r_[old_models, old_models, qwen_models]
    position = np.arange(len(old_weights)) % copy_rows
    groups = np.r_[np.where(position < GENIMAGE_ROWS, GENIMAGE, EXTRA), np.full(len(new_labels), QWEN)]

    qwen_x, qwen_rows = w3f_train.read_clean(repo / "features/g3w3/w3f/D1", repo / "results/g3w3/w3f/w3f_dev_D1.csv")
    old_dev, dev = common.load_dev(), DevSet(repo, qwen_rows)
    epochs = json.loads(EPOCHS_FILE.read_text())
    records, removed, hits = [], [], {}

    def evaluate(arm, seed, score, families):
        scores = {"qwen": np.asarray(score(qwen_x)), **{k: np.asarray(v) for k, v in old_dev.score(score).items()}}
        threshold = balanced_threshold([scores["qwen"][dev.calibration_real], scores["reddit"][dev.reddit_real],
                                        scores["photos"][dev.openfake_real]], TARGET_FPR)
        records.extend(r for r in family_table(arm, seed, scores, threshold, dev) if r["family"] in families)
        ai_models = qwen_rows.model[dev.select_ai]
        caught = scores["qwen"][dev.select_ai] >= threshold
        store = hits.setdefault(arm, np.zeros(len(caught)))
        for family in families:
            member = ai_models.isin(QWEN_FAMILIES[family]).to_numpy()
            store[member] += caught[member] / (1 if seed < 0 else len(SEEDS))

    def train(arm, keep, shares, families):
        subset = features[keep]
        second_mean, second_std = standardize_inplace(subset)
        weights = balanced_weights(labels[keep], groups[keep], base[keep], shares)
        for seed in SEEDS:
            net = fit_mlp(subset, labels[keep], weights, seed=seed, epochs=epochs, **MLP)
            evaluate(arm, seed, lambda x: mlp_scores(net, x, mean + std * second_mean, std * second_std), families)

    everyone = tuple(QWEN_FAMILIES)
    evaluate("g3w2", -1, load_ensemble(repo / "results/g3w/params_g3w2.npz", device="cuda"), everyone)
    train("r3", np.ones(len(labels), bool), SHARES_WITH_QWEN, everyone)
    for family in everyone:
        old_member = np.array([bool(re.search(OLD_NAME_PATTERNS[family], m, re.I)) for m in models]) & (groups == EXTRA)
        qwen_member = np.isin(models, QWEN_FAMILIES[family]) & (groups == QWEN)
        removed.append(dict(family=family, old_images=old_member.sum() // 2, qwen_images=qwen_member.sum() // 4,
                            old_names=", ".join(sorted(set(models[old_member])))))
        keep = ~(old_member | qwen_member)
        train("without_qwen", keep & (groups != QWEN), SHARES_WITHOUT_QWEN, (family,))
        train("family_out", keep, SHARES_WITH_QWEN, (family,))
        print(family, "bitti", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.out / "family_out_metrics.csv", index=False)
    pd.DataFrame(removed).to_csv(args.out / "family_out_removed.csv", index=False)

    ai = qwen_rows[dev.select_ai]
    family_of = {m: f for f, names in QWEN_FAMILIES.items() for m in names}
    families, prompts = ai.model.map(family_of).to_numpy(), pd.factorize(ai.prompt_id)[0]
    rng, total = np.random.default_rng(42), prompts.max() + 1
    draws = [rng.integers(0, total, total) for _ in range(2000)]
    differences = []
    for other in ("without_qwen", "r3", "g3w2"):
        delta = [family_recall(hits["family_out"], families, prompts, d) - family_recall(hits[other], families, prompts, d)
                 for d in [np.arange(total), *draws]]
        low, high = np.percentile(delta[1:], [2.5, 97.5])
        differences.append(dict(comparison=f"family_out - {other}", delta=delta[0], ci_low=low, ci_high=high))
    pd.DataFrame(differences).to_csv(args.out / "family_out_bootstrap.csv", index=False)

    table = pd.DataFrame(records).pivot_table(index="family", columns="arm", values=["recall", "auc"], sort=False)
    table.loc["mean"] = table.mean()
    print((table * 100).round(2).to_string())
    print(pd.DataFrame(removed).to_string())
    print(pd.DataFrame(differences).to_string())


if __name__ == "__main__":
    main()
