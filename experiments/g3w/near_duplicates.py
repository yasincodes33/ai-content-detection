"""Yeni eğitim görüntüleri ile sınav ve geliştirme kümeleri arasında yakın kopya taraması (L24_avg kosinüsü).

    python -I experiments/g3w/near_duplicates.py                                       # §8.35
    python -I experiments/g3w/near_duplicates.py modern_train phone_train reddit_train # §8.38
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

THRESHOLD = .95
MAIN_SETS = {"wildaigc": "clean/wildaigc", "cocoai": "clean/cocoai_test", "official_test": "clean/test_official",
             "own_and_g7d": "clean/g7d_K0"}
TRAIN_SETS = ("openfake_train", "fodb_train")
OTHER_SETS = ("reddit_dev", "openfake_dev", "fodb_dev", "openfake_test", "fodb_test", "own60", "frontier_test")


def normalized(X):
    X = np.asarray(X, np.float32)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def best_matches(train, other):
    best, where = np.zeros(len(train)), np.zeros(len(train), int)
    for i in range(0, len(other), E.CHUNK):
        sim = train @ other[i:i + E.CHUNK].T
        top = sim.max(1)
        better = top > best
        best[better], where[better] = top[better], i + sim.argmax(1)[better]
    return best, where


def main(train_sets):
    sys.stdout.reconfigure(encoding="utf-8")
    parts = [E.load_set(name) for name in train_sets]
    train = normalized(np.concatenate([X[:, 0, 2048:] for X, _, _ in parts]) + 1e-6)
    keys = np.concatenate([rows.key.values for _, _, rows in parts])
    source = np.concatenate([rows.source.values for _, _, rows in parts])
    others = {}
    for name, folder in MAIN_SETS.items():
        paths = pd.read_csv(E.MAIN_FEATURES / folder / "rows.csv", usecols=["path"]).path.values
        others[name] = (np.load(E.MAIN_FEATURES / folder / "L24_avg.npy"), paths)
    for name in OTHER_SETS:
        if not (E.FEATURES / f"{name}.npy").exists():
            print(f"{name}: özelliği yok, atlandı")
            continue
        X, _, rows = E.load_set(name)
        others[name] = (X[:, 0, 2048:], rows.key.values)
    found = []
    for name, (X, other_keys) in others.items():
        best, where = best_matches(train, normalized(X))
        hits = np.where(best >= THRESHOLD)[0]
        print(name, len(X), "en yüksek", np.sort(best)[::-1][:5].round(4), f"≥{THRESHOLD}: {len(hits)}", flush=True)
        found += [(name, keys[i], source[i], other_keys[where[i]], round(float(best[i]), 4)) for i in hits]
    columns = ["set", "train_key", "source", "match", "cosine"]
    suffix = "" if tuple(train_sets) == TRAIN_SETS else "_g3w2"
    pd.DataFrame(found, columns=columns).to_csv(E.RESULTS / f"near_duplicates{suffix}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or TRAIN_SETS)
