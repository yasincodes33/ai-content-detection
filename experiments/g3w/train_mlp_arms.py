"""§8.38: sinir ağı başlığı ve yeni veriyle kollar (yalnız geliştirme).

    python -I experiments/g3w/train_mlp_arms.py B0              # tur sayısı da burada seçilir (2 / 4 / 8)
    python -I experiments/g3w/train_mlp_arms.py B1t B1k B2t B2k
    python -I experiments/g3w/train_mlp_arms.py compare B0 B1t B1k …
    python -I experiments/g3w/train_mlp_arms.py photos B2t B2tf
Kol adı: veri (B0, B1, B2) + kırpma tarifi (t: bugünkü, k: iki kopya da kırpılmış) + isteğe bağlı f (Reddit'ten yalnız
fotoğrafa benzeyenler, photo_likeness.py). Skorlar features/g3w/arms/ altında.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.models.logistic import standardize_inplace  # noqa: E402

DATA = {"B0": (), "B1": ("modern_train", "phone_train"), "B2": ("modern_train", "phone_train", "reddit_train")}
RECIPES = {                         # (birinci kopya, ikinci kopyada yarı yarıya karışan iki görünüm)
    "t": ("jpeg", ("crop_same_scale", "rotate90")),
    "k": ("crop_jpeg", ("crop_same_scale", "crop_rotate90")),
}
MIX_SEEDS = {"modern_train": 21, "phone_train": 22, "reddit_train": 23}
MLP = dict(hidden=256, lr=1e-3, weight_decay=.1)
EPOCH_OPTIONS, SEEDS = (2, 4, 8), (0, 1, 2)
SCORES = E.FEATURES / "arms"
EPOCHS_FILE = E.RESULTS / "mlp_epochs.json"
FALSE_ALARM = .1


def photo_like(name):
    return pd.read_csv(E.FEATURES / f"{name}_photo.csv").photo.values >= .5


def load_remote(name, recipe, photos_only=False):
    """Akışla çıkarılan küme: (birinci kopya, ikinci kopya, y, kaynak)."""
    X, views, rows = E.load_set(name)
    first, mixed = RECIPES[recipe]
    excluded = set(json.loads((E.RESULTS / "excluded_keys_g3w2.json").read_text(encoding="utf-8")))   # yakın kopyalar
    keep = np.asarray(X[:, 0] != 0).any(1) & ~rows.key.isin(excluded).values    # okunamayanların özelliği sıfır
    if photos_only:
        keep &= photo_like(name)
    copy = E._mix_views(X, views, mixed, MIX_SEEDS[name])
    return X[:, views.index(first)][keep], copy[keep], rows.y.values[keep], rows.source.values[keep]


def load_new_copies(arm):
    """Kolun kopyaları: GenImage 64k + A4'ün yeni verisi + kolun eklediği kümeler (E.Copy listesi)."""
    data, recipe, photos_only = arm[:2], arm[2:3] or "t", arm.endswith("f")
    copies = E.load_arm("A4")
    extra = [load_remote(name, recipe, photos_only and name == "reddit_train") for name in DATA[data]]
    for c, copy in enumerate(copies):
        copy.new = np.concatenate([copy.new] + [e[c] for e in extra])
        copy.new_y = np.concatenate([copy.new_y] + [e[2] for e in extra])
        copy.new_source = np.concatenate([copy.new_source] + [e[3] for e in extra])
    print(arm, "yeni veri:", pd.Series(copies[0].new_source).value_counts().to_dict(), flush=True)
    return copies


def load_arm(arm):
    """(X float32, y, ağırlık)"""
    return E.stack(load_new_copies(arm), E.PHI)


def fit_and_score(data, dev, epochs):
    from src.models.mlp import fit_mlp, mlp_scores
    X, y, weight, mean, std = data
    runs = []
    for seed in SEEDS:
        net = fit_mlp(X, y, weight / weight.mean(), seed=seed, epochs=epochs, **MLP)
        runs.append(dev.score(lambda Z: mlp_scores(net, Z, mean, std)))
    return {part: np.mean([r[part] for r in runs], 0) for part in runs[0]}


def fodb_false_alarm(dev, scores):
    threshold = np.quantile(scores["reddit"][dev.real], 1 - FALSE_ALARM)
    return (scores["photos"][dev.photos_source == "fodb"] >= threshold).mean()


def report(name, dev, scores):
    result = E.evaluate(dev, scores)
    E.print_result(name, result)
    still, video = (E.catch_rate(scores["reddit"], m, dev.real, FALSE_ALARM) for m in (dev.still, dev.video))
    print(f"   Reddit yanlış alarmı %10 iken: duran yakalama %{100 * still:.1f}, video %{100 * video:.1f}, "
          f"FODB yanlış alarmı %{100 * fodb_false_alarm(dev, scores):.1f}", flush=True)
    return result


def train(arm, dev):
    X, y, weight = load_arm(arm)
    mean, std = standardize_inplace(X)
    data = (X, y, weight, mean, std)
    if arm == "B0":
        options = {e: fit_and_score(data, dev, e) for e in EPOCH_OPTIONS}
        results = {e: report(f"B0, {e} tur", dev, s) for e, s in options.items()}
        best = max(results, key=lambda e: results[e]["M"])
        EPOCHS_FILE.write_text(json.dumps(best), encoding="utf-8")
        scores = options[best]
    else:
        scores = fit_and_score(data, dev, json.loads(EPOCHS_FILE.read_text(encoding="utf-8")))
        report(arm, dev, scores)
    SCORES.mkdir(exist_ok=True)
    np.savez(SCORES / f"{arm}.npz", **scores)


def photo_auc(dev, scores):
    """Fotoğrafa benzeyen durağan YZ / Reddit gerçekleri: (AUC, DeLong bileşenleri)."""
    reddit = scores["reddit"]
    parts = E.placements(reddit[dev.still & photo_like("reddit_dev")], reddit[dev.real])
    return parts[0].mean(), parts


def compare_photos(a, b, dev):
    (auc_a, x), (auc_b, y) = (photo_auc(dev, dict(np.load(SCORES / f"{arm}.npz"))) for arm in (a, b))
    se = np.sqrt(sum((p - q).var(ddof=1) / len(p) for p, q in zip(x, y)))
    print(f"fotoğrafa benzeyen durağan YZ (n {len(x[0])}): {a} {100 * auc_a:.2f}, {b} {100 * auc_b:.2f}; "
          f"{b} − {a}: {E.ci_text(auc_b - auc_a, se)}")


def compare(arms, dev):
    results = {"G3": E.g3_result(dev)}
    E.print_result("G3", results["G3"])
    linear = dev.score_linear(*E.load_linear(E.RESULTS / "arm_A4.npz"))
    results["A4"] = report("A4 (doğrusal)", dev, linear)
    for arm in arms:
        results[arm] = report(arm, dev, dict(np.load(SCORES / f"{arm}.npz")))
    names = list(results)[1:]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            print(f"{b} − {a}: ΔM {E.ci_text(*E.paired_difference(results[b], results[a]))}; "
                  f"eş boyut {100 * (results[b]['same_size'] - results[a]['same_size']):+.2f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    dev_set = E.load_dev()
    if sys.argv[1] == "compare":
        compare(sys.argv[2:], dev_set)
    elif sys.argv[1] == "photos":
        for other in sys.argv[3:]:
            compare_photos(sys.argv[2], other, dev_set)
    else:
        for arm_name in sys.argv[1:]:
            train(arm_name, dev_set)
