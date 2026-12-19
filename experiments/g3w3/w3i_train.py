"""W3-I: G3-W3'ün tam eğitimi, eşikleri ve doğrulama karşılaştırması (docs/w3i_expectations.md).

GenImage 256 bin × 2 kopya + eski ek kaynaklar 20.317 × 2 + Qwen ve gerçek eşleri 21.600 × 2; beş ağın ortalaması.
Yalnız geliştirme verisi kullanılır. Sitedeki G3-W2 değişmez; aday model ayrı dosyaya bir kez yazılır.

    python experiments/g3w3/w3i_train.py train      # modeli eğitir ve yazar
    python experiments/g3w3/w3i_train.py validate   # eşikleri dondurur, G3-W2 ile karşılaştırır
"""
import datetime
import hashlib
import itertools
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/g3w3")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from experiments.g3w import common as E  # noqa: E402
from experiments.g3w.freeze_g3w2 import limits  # noqa: E402
from experiments.g3w.train_final import fill, final_blocks, second_labels  # noqa: E402
from experiments.g3w.train_final_mlp import _genimage_block_count  # noqa: E402
from experiments.g3w.train_mlp_arms import EPOCHS_FILE, MLP, load_new_copies  # noqa: E402
from real_weight_pilot import DevSet, balanced_threshold  # noqa: E402
from src.models.logistic import standardize_inplace  # noqa: E402
from src.models.mlp import fit_mlp, load_ensemble, save_ensemble  # noqa: E402
import w3f_train  # noqa: E402

SEEDS, TARGET_FPR = (0, 1, 2, 3, 4), .05
GENIMAGE_SHARE, EXTRA_SHARE, QWEN_SHARE = .325, .325, .35
RESULTS, CACHE = REPO / "results/g3w3/w3i", REPO / "features/g3w3/w3i"
OUTPUT, G3W2 = RESULTS / "params_g3w3.npz", E.RESULTS / "params_g3w2.npz"


def training_data():
    """(X, y, ağırlık). Satır sırası: GenImage JPEG kopyası, GenImage ikinci kopya, ek kaynaklar × 2, Qwen × 2."""
    genimage_y = pd.read_csv(E.MAIN_FEATURES / "jpeg_only" / "train_v2" / "rows.csv", usecols=["label"]).label.values
    n, copies = len(genimage_y), load_new_copies("B2t")
    extra = copies[0]
    rows = pd.read_csv(RESULTS / "w3i_train_rows.csv")
    assert np.load(CACHE / "train_A2_done.npy").all()
    qwen = np.load(CACHE / "train_A2.npy", mmap_mode="r")

    y = np.r_[genimage_y, second_labels(genimage_y), extra.new_y, extra.new_y, rows.y, rows.y]
    genimage = itertools.islice(final_blocks(), _genimage_block_count(n))
    X = fill(itertools.chain(genimage, (c.new for c in copies), (qwen[:, 0], qwen[:, 1])), len(y))

    extra_weight = E.new_data_weights(extra.new_y, extra.new_source, 1, 1)      # toplamı 1, sınıflar eşit, FODB iki kat
    assert genimage_y.mean() == .5 and rows.y.mean() == .5
    weight = np.r_[np.full(2 * n, GENIMAGE_SHARE / (2 * n)), np.tile(extra_weight * EXTRA_SHARE / 2, 2),
                   np.full(2 * len(rows), QWEN_SHARE / (2 * len(rows)))]
    assert np.isclose(weight.sum(), 1) and np.isclose(weight[y == 0].sum(), .5)
    return X, y, weight, 2 * n + 2 * len(extra.new_y)


def check_old_rows(X, old_rows):
    """Eski satırlar G3-W2'nin eğitildiği satırlarla aynı mı? Kayıtlı ortalamayla karşılaştırılır."""
    total = sum(X[i:min(i + 4096, old_rows)].sum(0, dtype=np.float64) for i in range(0, old_rows, 4096))
    difference = float(np.abs(total / old_rows - np.load(G3W2)["mean"]).max())
    if difference > 1e-4:
        raise ValueError(f"Eski eğitim satırları G3-W2'ninkilerle uyuşmuyor: {difference}")
    return difference


def train():
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT.name} zaten var, üzerine yazılmaz.")
    epochs = json.loads(EPOCHS_FILE.read_text(encoding="utf-8"))
    X, y, weight, old_rows = training_data()
    difference = check_old_rows(X, old_rows)
    print(X.shape, f"{epochs} tur, eski satır ortalamasının G3-W2'den farkı {difference:.2e}", flush=True)
    mean, std = standardize_inplace(X)
    nets = []
    for seed in SEEDS:
        nets.append(fit_mlp(X, y, weight / weight.mean(), seed=seed, epochs=epochs, **MLP))
        print("tohum", seed, "bitti", flush=True)
    save_ensemble(OUTPUT, nets, mean, std, arm="M2_D1_A2_R3", epochs=epochs, seeds=np.array(SEEDS))
    record = dict(rows=len(y), old_rows=old_rows, qwen_rows=len(y) - old_rows, epochs=epochs, seeds=SEEDS, architecture=MLP,
                  shares=dict(genimage=GENIMAGE_SHARE, extra=EXTRA_SHARE, qwen=QWEN_SHARE),
                  old_row_mean_difference=difference, sha256=hashlib.sha256(OUTPUT.read_bytes()).hexdigest())
    (RESULTS / "w3i_training.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("SHA256", record["sha256"])


def freeze(name, scores, old_dev, dev):
    """Karşılaştırma eşiği (üç kaynak, %5) ve sitenin G3-W2 kuralıyla konan bölgeleri."""
    threshold = balanced_threshold([scores["qwen"][dev.calibration_real], scores["reddit"][dev.reddit_real],
                                    scores["photos"][dev.openfake_real]], TARGET_FPR)
    real, still = scores["reddit"][old_dev.real], scores["reddit"][old_dev.still]
    lower, upper = limits(real, still)
    fit = LogisticRegression(C=1e6, class_weight="balanced").fit(
        np.r_[real, still][:, None], np.r_[np.zeros(len(real)), np.ones(len(still))])
    return dict(model=name, comparison_threshold=float(threshold), lower=lower, upper=upper,
                probability=dict(slope=float(fit.coef_[0, 0]), intercept=float(fit.intercept_[0])))


def zone_shares(scores, frozen):
    return dict(real=(scores <= frozen["lower"]).mean(), unsure=((scores > frozen["lower"]) & (scores < frozen["upper"])).mean(),
                ai=(scores >= frozen["upper"]).mean())


def validate():
    qwen_x, qwen_rows = w3f_train.read_clean(REPO / "features/g3w3/w3f/D1", REPO / "results/g3w3/w3f/w3f_dev_D1.csv")
    stress_x = np.load(REPO / "features/g3w3/w3g/stress.npy", mmap_mode="r")
    stress_rows = pd.read_csv(REPO / "features/g3w3/w3g/stress_rows.csv")
    old_dev, dev = E.load_dev(), DevSet(REPO, qwen_rows)
    pilots = [REPO / f"features/g3w3/w3h/weights/candidate_models/R3_seed{s}.npz" for s in (0, 1, 2)]
    models = [("g3w2", G3W2), *[("r3_pilot", p) for p in pilots], ("g3w3", OUTPUT)]
    metrics, frozen, zones, stress, by_model = [], {}, [], [], []
    for name, path in models:
        score = load_ensemble(path, device="cuda")
        scores = {"qwen": np.asarray(score(qwen_x)), **{k: np.asarray(v) for k, v in old_dev.score(score).items()}}
        metrics.append(dict(model=name, **dev.metrics(scores, TARGET_FPR), old_m=E.evaluate(old_dev, scores)["M"]))
        if name == "r3_pilot":
            continue
        frozen[name] = freeze(name, scores, old_dev, dev) | dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        limit = frozen[name]["comparison_threshold"]
        ai = qwen_rows[dev.select_ai].assign(recall=scores["qwen"][dev.select_ai] >= limit)
        for column in ("model", "content_domain"):
            by_model += [dict(detector=name, group=column, value=k, recall=v) for k, v in ai.groupby(column).recall.mean().items()]
        parts = {"qwen_select_real": scores["qwen"][dev.select_real], "qwen_select_ai": scores["qwen"][dev.select_ai],
                 "reddit_real": scores["reddit"][old_dev.real], "reddit_still_ai": scores["reddit"][old_dev.still],
                 "openfake_real": scores["photos"][dev.openfake_real], "openfake_ai": scores["photos"][dev.photo_y == 1],
                 "fodb_real": scores["photos"][old_dev.photos_source == "fodb"],
                 "genimage_real": scores["val"][dev.genimage_y == 0], "genimage_ai": scores["val"][dev.genimage_y == 1]}
        zones += [dict(model=name, part=part, **zone_shares(s, frozen[name])) for part, s in parts.items()]
        select = stress_rows.split.eq("select").to_numpy()
        clean = qwen_rows.pair_id.isin(stress_rows.pair_id[select]).to_numpy() & qwen_rows.split.eq("select").to_numpy()
        conditions = {"clean": (scores["qwen"][clean], qwen_rows.y.to_numpy()[clean])}
        for i, condition in enumerate(("jpeg50", "scale384")):
            conditions[condition] = (np.asarray(score(stress_x[:, i]))[select], stress_rows.y.to_numpy()[select])
        for condition, (s, y) in conditions.items():
            recall, fpr = (s[y == 1] >= limit).mean(), (s[y == 0] >= limit).mean()
            stress.append(dict(model=name, condition=condition, recall=recall, fpr=fpr, balanced_accuracy=(recall + 1 - fpr) / 2))

    thresholds = RESULTS / "w3i_frozen.json"
    if thresholds.exists():
        raise FileExistsError(f"{thresholds.name} zaten var; dondurulan eşikler korunuyor.")
    payload = dict(date=str(datetime.date.today()), comparison_rule="Qwen kalibrasyon + Reddit + OpenFake gerçekleri, eşit pay, ortalama %5",
                   zone_rule="Reddit geliştirme: üst sınır gerçeklerin %97, alt sınır durağan YZ'nin %3 yüzdeliği", models=frozen)
    thresholds.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tables = dict(validation=pd.DataFrame(metrics).groupby("model", sort=False).mean(), zones=pd.DataFrame(zones).set_index(["model", "part"]),
                  stress=pd.DataFrame(stress).set_index(["model", "condition"]),
                  groups=pd.DataFrame(by_model).pivot(index=["group", "value"], columns="detector", values="recall"))
    for name, table in tables.items():
        table.to_csv(RESULTS / f"w3i_{name}.csv")
        print(f"\n{name}\n{(table * 100).round(2).to_string()}")
    print(json.dumps(frozen, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"train": train, "validate": validate}[sys.argv[1]]()
