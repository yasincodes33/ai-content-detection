"""§8.38'de akışla okunacak görüntülerin satır listeleri. Görüntü indirmez; etiket dosyalarından seçer.

    python -I experiments/g3w/build_remote_manifests.py <Reddit etiketleri> <GPTtrace etiketleri> <frontier etiketleri>
Reddit seçimi tohumla rastgeledir; GPTtrace etiketleri rastgele seçilmiş 16 + 11 dosyadan okunur. Toplam boyut
onaylanan indirme sınırını aşmaz.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.g3w.paths import RESULTS  # noqa: E402

SEED = 42
OPENFAKE = ("ComplexDataLab/OpenFake", "d55c35d7425ae688a161c5026000352e0e91d331")
GPTTRACE = ("nakas/gpttrace-img-v2", "8eaf7822767bf65b670880c8c824546e0d68e8f1")
FRONTIER = ("wasitaigeneratedcom/frontier-image-video-bench-2026-10", "e6a8b83d15fab1da958848368fcd07e943afafd0")
REAL_MEGABYTES, OTHER_AI_MEGABYTES, AIART_MEGABYTES = 3800, 2300, 2000
MIN_IMAGES = 60                     # rastgele seçilen satır grubunda en az bu kadar duran görüntü olsun
EXCLUDED_SUBREDDITS = {"deepdream"}
COLUMNS = ["key", "repo", "revision", "file", "row_group", "row_in_group", "column", "y", "source", "model"]


def save(rows, name):
    rows = rows.sort_values(["file", "row_group", "row_in_group"])
    rows[COLUMNS].to_csv(RESULTS / f"{name}.csv", index=False)
    print(name, len(rows), rows.y.value_counts().to_dict(), rows.model.value_counts().head(40).to_dict())


def take_groups(rows, megabytes, title, cheapest=False):
    """Boyut sınırına kadar satır grubu seçer: rastgele ya da (seyrek alt dizinlerde) görüntü başına en az MB'lı."""
    groups = [g for _, g in rows.groupby(["file", "row_group"])]
    if cheapest:
        groups.sort(key=lambda g: g.rg_mb.iloc[0] / len(g))
    else:
        groups = [g for g in groups if len(g) >= MIN_IMAGES]
        groups = [groups[i] for i in np.random.default_rng(SEED).permutation(len(groups))]
    total = np.cumsum([g.rg_mb.iloc[0] for g in groups])
    chosen = pd.concat(groups[:int((total <= megabytes).sum())])
    print(f"reddit {title}: {len(chosen)} görüntü, {total[total <= megabytes].max():.0f} MB")
    return chosen


def reddit(labels_file):
    """OpenFake Reddit eki: duran görüntüler. Video kareleri alınmaz (gerçek karşılıkları yok)."""
    rows = pd.read_csv(labels_file).rename(columns={"rg": "row_group"})
    rows["row_in_group"] = rows.groupby(["file", "row_group"]).cumcount()
    rows = rows[(rows.type == "image") & ~rows.subreddit.isin(EXCLUDED_SUBREDDITS)].drop_duplicates("image_sha256")
    real, ai = rows[rows.label == "real"], rows[rows.label == "fake"]
    is_other = ai.subreddit != "aiart"
    rows = pd.concat([
        take_groups(real, REAL_MEGABYTES, "gerçek"),
        take_groups(ai[is_other], OTHER_AI_MEGABYTES, "YZ, küçük alt dizinler", cheapest=True),
        take_groups(ai[~is_other], AIART_MEGABYTES, "YZ, aiart")]).drop_duplicates("image_sha256")
    rows["key"], rows["y"], rows["model"] = rows.image_sha256, (rows.label == "fake").astype(int), rows.subreddit
    rows["repo"], rows["revision"], rows["column"] = *OPENFAKE, "image"
    rows["file"] = "supplement/reddit/2026-11/" + rows.file
    rows["source"] = np.where(rows.y == 1, "reddit_ai", "reddit_photo")
    save(rows, "reddit_train")


def gpttrace(labels_file):
    """Güncel üretken modeller (Rapidata) ve telefon fotoğrafları (Wikimedia)."""
    rows = pd.read_csv(labels_file).rename(columns={"rg": "row_group", "row_in_rg": "row_in_group", "gen": "model"})
    rows["repo"], rows["revision"], rows["column"], rows["key"] = *GPTTRACE, "image", rows.id
    rows["y"] = (rows.label == "ai").astype(int)

    phone = rows[rows.file.str.contains("ext/ccbyphone-")].copy()
    phone["source"], phone["model"] = "phone", "phone"
    save(phone, "phone_train")

    modern = rows[rows.file.str.contains("ext/rapid-|ext/rapidt2i-") & (rows.y == 1)].drop_duplicates("id").copy()
    modern["source"] = "modern_ai"
    save(modern, "modern_train")


def frontier(labels_file):
    """Yalnız sınav (S9): güncel modellerin görüntüleri ve sosyal medya kopyaları. Videolar alınmaz."""
    rows = pd.read_csv(labels_file)
    rows = rows[rows.media == "image"].copy()
    rows["key"], rows["y"] = rows.variant + "/" + rows.id, (rows.label == "ai").astype(int)
    rows["repo"], rows["revision"], rows["column"] = *FRONTIER, "file"
    rows["row_group"] = rows["row_in_group"] = 0
    rows["source"], rows["model"] = rows.variant, rows.generator.fillna("real")
    save(rows, "frontier_test")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    reddit(sys.argv[1])
    if len(sys.argv) > 2:
        gpttrace(sys.argv[2])
    if len(sys.argv) > 3:
        frontier(sys.argv[3])
