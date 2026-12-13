"""G3-W2 listelerinin ayrıklığı. Görüntü okumaz, deney başlatmaz."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from experiments.g3w.paths import MAIN_FEATURES, RESULTS, SPLITS


def table(name, *columns):
    data = pd.read_csv(RESULTS / f"{name}.csv", usecols=list(columns), dtype=str)
    assert not data.empty and not data.isna().any().any(), name
    return data


def disjoint(*groups):
    for left, right in combinations(groups, 2):
        assert set(left).isdisjoint(right), "Aynı kimlik birden fazla bölümde bulundu."


def test_openfake_and_reddit_hashes():
    groups = []
    for name, column, size in [
        ("openfake_train", "key", 6470), ("openfake_dev", "key", 1145), ("openfake_test", "key", 7006),
        ("reddit_train", "key", 4873), ("reddit_dev", "image_sha256", 2497),
    ]:
        keys = table(name, column)[column]
        assert len(keys) == keys.nunique() == size, name
        assert keys.str.fullmatch("[0-9a-f]{64}").all(), name
        groups.append(keys)
    disjoint(*groups)


def test_fodb_scenes_and_held_out_phones():
    train, dev, test = [table(f"fodb_{split}", "key", "scene", "phone") for split in ("train", "dev", "test")]
    assert [len(x) for x in (train, dev, test)] == [480, 540, 864]
    for group in (train, dev, test):
        assert group.key.is_unique
    disjoint(train.key, dev.key, test.key)
    disjoint(train.scene, dev.scene, test.scene)
    disjoint(set(train.phone) | set(dev.phone), test.phone)
    assert test.phone.nunique() == 3


def test_excluded_training_keys():
    flagged = table("near_duplicates_g3w2", "train_key")
    excluded = json.loads((RESULTS / "excluded_keys_g3w2.json").read_text(encoding="utf-8"))
    assert len(excluded) == 11 and set(excluded) == set(flagged.train_key)
    training = [table(name, "key").key for name in ("modern_train", "phone_train", "reddit_train")]
    assert set(excluded) <= set().union(*training)
    disjoint(*training, table("frontier_test", "key").key)


def test_remote_filter_rejects_duplicates_and_missing_features(monkeypatch):
    from experiments.g3w import train_mlp_arms as arms

    excluded = json.loads((RESULTS / "excluded_keys_g3w2.json").read_text(encoding="utf-8"))
    rows = pd.DataFrame({"key": ["valid", excluded[0], "missing"], "y": [0, 1, 1], "source": ["a", "b", "c"]})
    features = np.ones((3, 3, 4), dtype=np.float32)
    features[2, 0] = 0
    views = ["jpeg", "crop_same_scale", "rotate90"]
    monkeypatch.setattr(arms.E, "load_set", lambda name: (features, views, rows))
    first, second, labels, sources = arms.load_remote("reddit_train", "t")
    assert first.shape == second.shape == (1, 4)
    assert labels.tolist() == [0] and sources.tolist() == ["a"]


def test_genimage_second_copy_partition():
    names = ("genimage_64k", "genimage_rest_crop", "genimage_rest_rotate")
    rows = pd.concat([table(name, "ix", "path") for name in names])
    assert rows.path.is_unique
    np.testing.assert_array_equal(np.sort(rows.ix.astype(int)), np.arange(256000))
    val = pd.read_csv(SPLITS / "v2_val_sel.csv", usecols=["path"])
    assert val.path.nunique() == len(val) == 64000
    sample = table("val_4k", "key")
    assert sample.key.nunique() == 4000 and set(sample.key) <= set(val.path)
    disjoint(rows.path, val.path)


def test_local_genimage_full_split_hashes():
    """Büyük listeler yalnız eğitim makinesinde bulunur."""
    if not all((SPLITS / f"v2_{name}.csv").is_file() for name in ("g1", "g2")):
        pytest.skip("Yerel GenImage manifestleri kurulu değil.")
    columns = ["split", "path", "md5"]
    train = pd.read_csv(SPLITS / "v2_g2.csv", usecols=columns)
    val = pd.read_csv(SPLITS / "v2_val_sel.csv", usecols=columns)
    test = pd.read_csv(SPLITS / "v2_g1.csv", usecols=columns).query("split == 'test_official'")
    for rows, size in [(train, 256000), (val, 64000), (test, 99989)]:
        assert rows.path.nunique() == len(rows) == size
        assert rows.md5.notna().all() and rows.md5.str.fullmatch("[a-f0-9]{32}").all()
    disjoint(train.path, val.path, test.path)
    disjoint(train.md5, val.md5, test.md5)
    # Resmî sınavın kendi içinde 29 tekrar var. Sınav listesi değişirse ayrıca incele.
    assert test.md5.nunique() == 99960


def test_local_training_rows_match_features():
    from experiments.g3w.train_final import second_labels

    path = MAIN_FEATURES / "jpeg_only/train_v2/rows.csv"
    if not path.exists():
        pytest.skip("Yerel eğitim satırları yok.")
    train = pd.read_csv(path, usecols=["path", "label"])
    labels = second_labels(train.label.to_numpy())
    assert len(labels) == len(train) == 256000
    for name in ("genimage_64k", "genimage_rest_crop", "genimage_rest_rotate"):
        rows = table(name, "ix", "path")
        np.testing.assert_array_equal(train.path.to_numpy()[rows.ix.astype(int)], rows.path.to_numpy())
