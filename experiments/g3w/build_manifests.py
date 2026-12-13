"""G3-W kümelerinin satır listeleri (§8.35): hangi görüntü, hangi bölümde. Görüntü okumaz.

Girdi: openfake_train_rows.csv ve fodb_rows.csv (dosya başlıklarından okunur); --reddit-rows verilirse OpenFake
Reddit'in ilk parçasının satır listesi.
"""
import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.g3w.paths import MAIN_FEATURES, RESULTS, SPLITS  # noqa: E402

SEED = 42
DEV_SHARE = .15
MIN_SHORT_SIDE = 200
SUBSAMPLING_420 = 2


def stable_hash(tag, value, digits):
    return int(hashlib.md5(f"{SEED}:{tag}:{value}".encode()).hexdigest()[:digits], 16)


def save(rows, name):
    rows.to_csv(RESULTS / f"{name}.csv", index=False)
    print(name, len(rows), rows.groupby(["source", "y"]).size().to_dict())


def openfake():
    """OpenFake core: eğitim ve geliştirme. JPEG olmayanlara gerçeklerin kalite dağılımından hedef atanır."""
    rows = pd.read_csv(RESULTS / "openfake_train_rows.csv")
    rows["short_side"] = rows[["w", "h"]].min(axis=1)
    reason = pd.Series("", index=rows.index)
    reason[(rows.label == "fake") & rows.type.isin(["video", "base-watermarked"])] = "video/filigran"
    reason[(reason == "") & (rows.short_side < MIN_SHORT_SIDE)] = f"kısa kenar < {MIN_SHORT_SIDE}"
    reason[(reason == "") & rows.sha.duplicated()] = "yinelenen"
    print("çıkarılan:", reason[reason != ""].value_counts().to_dict())
    rows = rows[reason == ""].copy()

    rows["key"], rows["y"] = rows.sha, (rows.label == "fake").astype(int)
    rows["source"] = rows.model.where(rows.y == 0, "openfake_ai")
    is_dev = rows.sha.map(lambda s: stable_hash("bol", s, 12) / 16 ** 12) < DEV_SHARE
    rows["split"] = np.where(is_dev, "dev", "train")

    real = rows[(rows.y == 0) & rows.q.notna()]
    pool = [(int(q), int(s) if s in (0, 1, 2) else SUBSAMPLING_420) for q, s in zip(real.q, real.ss)]
    target = [(0, 0) if fmt == "JPEG" else pool[stable_hash("esit", sha, 8) % len(pool)]
              for fmt, sha in zip(rows.fmt, rows.sha)]
    rows["target_quality"], rows["target_subsampling"] = zip(*target)

    columns = ["key", "file", "row_index", "y", "source", "model", "type", "w", "h", "short_side", "fmt", "q", "split",
               "target_quality", "target_subsampling"]
    rows = rows.sort_values(["file", "row_index"])
    for split in ("train", "dev"):
        save(rows.loc[rows.split == split, columns], f"openfake_{split}")


def fodb():
    """FODB: telefon ve sahne ayrık eğitim / geliştirme / sınav."""
    rows = pd.read_csv(RESULTS / "fodb_rows.csv", dtype={"scene": str})
    rng = np.random.default_rng(SEED)
    test_phones = sorted(rng.permutation(sorted(rows.phone.unique()))[:3])
    scenes = list(rng.permutation(sorted(rows.scene.unique())))
    train_scenes, dev_scenes, test_scenes = scenes[:80], scenes[80:95], scenes[95:]
    rows["key"], rows["y"], rows["short_side"] = rows.path, 0, rows[["w", "h"]].min(axis=1)
    rows["target_quality"] = rows["target_subsampling"] = 0
    rows["source"] = "fodb_" + rows.source
    seen = ~rows.phone.isin(test_phones)
    save(rows[seen & rows.scene.isin(train_scenes) & (rows.source == "fodb_orig")], "fodb_train")
    save(rows[seen & rows.scene.isin(dev_scenes)], "fodb_dev")
    save(rows[~seen & rows.scene.isin(test_scenes)], "fodb_test")


def reddit(rows_file):
    """OpenFake Reddit testinin ilk parçası (geliştirme): gerçekler, duran YZ ve G7-D'de kullanılan video kareleri."""
    rows = pd.read_csv(rows_file)
    rows["row_index"] = np.arange(len(rows))
    g7d = pd.read_csv(MAIN_FEATURES / "clean" / "g7d_K0" / "rows.csv")
    used = set(g7d[g7d.generator.isin(["of_gercek", "of_yz"])].stem)
    rows["y"] = (rows.label == "fake").astype(int)
    rows = rows.drop_duplicates("image_sha256").rename(columns={"kk": "short_side"})
    rows = rows[(rows.y == 0) | (rows.type == "image") | rows.row_id.isin(used)].copy()
    ai_kind = np.where(rows.type == "image", "reddit_still", "reddit_video")
    rows["key"], rows["source"] = rows.row_id, np.where(rows.y == 0, "reddit_real", ai_kind)
    rows["target_quality"] = rows["target_subsampling"] = 0
    save(rows[["key", "row_id", "image_sha256", "row_index", "y", "source", "type", "w", "h", "short_side",
               "target_quality", "target_subsampling"]], "reddit_dev")


def genimage():
    """GenImage eğitiminden 64 bin (üretken model × sınıf başına 4.000) ve val_sel'den 4 bin."""
    def finish(rows, name, columns):
        rows["key"], rows["y"], rows["source"] = rows.path, rows.label, rows.generator
        rows["target_quality"] = rows["target_subsampling"] = 0
        save(rows[columns + ["y", "source", "target_quality", "target_subsampling"]], name)

    train = pd.read_csv(MAIN_FEATURES / "jpeg_only" / "train_v2" / "rows.csv")
    train["ix"] = np.arange(len(train))
    train = train.groupby(["generator", "label"]).sample(4000, random_state=SEED).sort_values("ix")
    val = pd.read_csv(SPLITS / "v2_val_sel.csv")
    val = val.groupby(["generator", "label"]).sample(250, random_state=SEED).sort_index()
    if set(val.path) & set(train.path):
        raise ValueError("Eğitim ve doğrulama satırları çakışıyor.")
    finish(train, "genimage_64k", ["key", "path", "ix"])
    finish(val, "val_4k", ["key", "path"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reddit-rows", help="OpenFake Reddit 0. parçanın satır listesi (CSV)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    openfake()
    fodb()
    genimage()
    if args.reddit_rows:
        reddit(args.reddit_rows)
