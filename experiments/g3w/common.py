"""G3-W deneylerinin ortak parçaları: özellik okuma, eğitim kolları, geliştirme kümesi ve ölçütler (§8.35).

Geliştirme ölçütü M = üç AUC'nin ortalaması: Reddit gerçek / duran YZ, Reddit gerçek / video karesi,
OpenFake-dev + FODB-dev. Koruma ölçütü: GenImage val_sel AUC'si en çok 0,3 puan düşebilir.
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, os.environ.get("NT", "8"))      # numpy içe aktarılmadan önce

import itertools  # noqa: E402
import json  # noqa: E402
from dataclasses import dataclass  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from experiments.g3w.paths import FEATURES, G3_PARAMS, MAIN_FEATURES, RESULTS, SPLITS  # noqa: E402

KEYS = ("L18_avg", "L23_avg", "L24_avg")
DIM = 3072
CHUNK = 8192
PHI = .5                            # yeni verinin toplam ağırlıktaki payı
FODB_WEIGHT = 2.
MAX_VAL_LOSS = .003
BROKEN_MODEL = "tiny-random-sana"   # OpenFake'te gürültü üreten sınama modeli; görüntü değil


# --- Özellik okuma ---

class MainFeatures:
    """Ana hattın kayıtlı L18/L23/L24 özelliklerini tek dizi gibi okur (memmap)."""

    def __init__(self, folder):
        self.parts = [np.load(MAIN_FEATURES / folder / f"{k}.npy", mmap_mode="r") for k in KEYS]

    def __len__(self):
        return len(self.parts[0])

    def __getitem__(self, idx):
        return np.concatenate([p[idx] for p in self.parts], 1)


def load_set(name):
    """G3-W kümesi: (özellikler [n, görünüm, 3072], görünüm adları, satırlar)."""
    X = np.load(FEATURES / f"{name}.npy", mmap_mode="r")
    views = json.loads((FEATURES / f"{name}.json").read_text(encoding="utf-8"))["views"]
    return X, views, pd.read_csv(RESULTS / f"{name}.csv")


def load_linear(path):
    p = np.load(path)
    return p["w"], float(p["b"])


def linear_scores(X, w, b):
    w32 = w.astype(np.float32)
    parts = [np.asarray(X[i:i + CHUNK], np.float32) @ w32 for i in range(0, len(X), CHUNK)]
    return np.concatenate(parts) + np.float32(b)


# --- Geliştirme kümesi ---

@dataclass
class DevSet:
    reddit: np.ndarray
    reddit_source: np.ndarray       # reddit_real | reddit_still | reddit_video
    reddit_short: np.ndarray        # kısa kenar (px)
    photos: np.ndarray              # OpenFake-dev + FODB-dev (yalnız özgün dosyalar)
    photos_y: np.ndarray
    photos_source: np.ndarray       # openfake_ai | pexels | laion | fodb
    photos_short: np.ndarray
    val: np.ndarray                 # GenImage val_sel
    val_y: np.ndarray

    @property
    def real(self):
        return self.reddit_source == "reddit_real"

    @property
    def still(self):
        return self.reddit_source == "reddit_still"

    @property
    def video(self):
        return self.reddit_source == "reddit_video"

    def score(self, fn):
        """fn: özellik dizisi → skor. Üç parçanın skorlarını döndürür."""
        return {part: fn(getattr(self, part)) for part in ("reddit", "photos", "val")}

    def score_linear(self, w, b):
        return self.score(lambda X: linear_scores(X, w, b))


def _load_val_sel():
    rows = pd.read_csv(SPLITS / "v2_val_sel.csv")
    X, filled = np.zeros((len(rows), DIM), np.float16), np.zeros(len(rows), bool)
    for folder in ("clean/val_v2", "clean/val_sd14"):
        paths = pd.read_csv(MAIN_FEATURES / folder / "rows.csv", usecols=["path"]).path
        pos = pd.Series(np.arange(len(paths)), index=paths)
        pos = pos[~pos.index.duplicated()]
        todo = rows.path.isin(pos.index).values & ~filled
        if todo.any():
            X[todo] = MainFeatures(folder)[pos.loc[rows.path[todo]].values]
            filled |= todo
    if not filled.all():
        raise ValueError(f"özelliği bulunamayan val_sel satırı: {(~filled).sum()}")
    return X, rows.label.values


def load_dev():
    X, views, rows = load_set("reddit_dev")
    reddit, reddit_rows = np.asarray(X[:, views.index("raw")], np.float32), rows

    X, views, rows = load_set("openfake_dev")
    keep = (rows.model != BROKEN_MODEL).values
    openfake, openfake_rows = X[:, views.index("raw")][keep], rows[keep]

    X, views, rows = load_set("fodb_dev")
    keep = (rows.source == "fodb_orig").values
    fodb, fodb_rows = X[keep][:, views.index("upright")], rows[keep]

    val, val_y = _load_val_sel()
    return DevSet(
        reddit=reddit, reddit_source=reddit_rows.source.values, reddit_short=reddit_rows.short_side.values,
        photos=np.concatenate([openfake, fodb]).astype(np.float32),
        photos_y=np.r_[openfake_rows.y.values, np.zeros(len(fodb), int)],
        photos_source=np.r_[openfake_rows.source.values, np.full(len(fodb), "fodb")],
        photos_short=np.r_[openfake_rows.short_side.values, fodb_rows.short_side.values],
        val=val, val_y=val_y)


# --- Ölçütler ---

def placements(pos, neg):
    """DeLong bileşenleri: (pozitif başına, negatif başına) sıra payları. Her ikisinin ortalaması AUC'dir."""
    ranks, m, n = rankdata(np.r_[pos, neg]), len(pos), len(neg)
    return (ranks[:m] - rankdata(pos)) / n, 1 - (ranks[m:] - rankdata(neg)) / m


def evaluate(dev, scores):
    """Geliştirme ölçütleri. "components" eşleştirilmiş güven aralığı için saklanır."""
    reddit, photos, ai = scores["reddit"], scores["photos"], dev.photos_y == 1
    still_p, still_n = placements(reddit[dev.still], reddit[dev.real])
    video_p, video_n = placements(reddit[dev.video], reddit[dev.real])
    photo_p, photo_n = placements(photos[ai], photos[~ai])
    same_size = (dev.reddit_short >= 600) & (dev.reddit_short <= 1300)
    still, video, photo = still_p.mean(), video_p.mean(), photo_p.mean()
    return dict(
        M=(still + video + photo) / 3, still=still, video=video, photos=photo,
        val=roc_auc_score(dev.val_y, scores["val"]),
        same_size=roc_auc_score((~dev.real[same_size]).astype(int), reddit[same_size]),
        components=[still_p / 3, video_p / 3, (still_n + video_n) / 3, photo_p / 3, photo_n / 3])


def paired_difference(a, b):
    """İki modelin M farkı ve standart hatası (aynı görüntüler)."""
    var = sum((x - y).var(ddof=1) / len(x) for x, y in zip(a["components"], b["components"]))
    return a["M"] - b["M"], np.sqrt(var)


def ci_text(diff, se):
    return f"{100 * diff:+.2f} [{100 * (diff - 1.96 * se):+.2f}; {100 * (diff + 1.96 * se):+.2f}]"


def catch_rate(scores, ai, real, false_alarm):
    """Gerçeklerin false_alarm payına yanlış alarm verilen eşikte YZ yakalama oranı."""
    return (scores[ai] >= np.quantile(scores[real], 1 - false_alarm)).mean()


def print_result(name, r):
    print(f"{name:28s} M {100 * r['M']:.2f} | duran {100 * r['still']:.2f} video {100 * r['video']:.2f} | "
          f"OF-dev {100 * r['photos']:.2f} | eş boyut {100 * r['same_size']:.2f} | val_sel {100 * r['val']:.3f}",
          flush=True)


def g3_result(dev):
    return evaluate(dev, dev.score_linear(*load_linear(G3_PARAMS)))


# --- Eğitim verisi ---

ARMS = {                            # kol → ikinci kopyada kullanılan görünümler
    "A1": (),
    "A2": ("crop_resized",),
    "A3": ("crop_same_scale",),
    "A4": ("crop_same_scale", "rotate90"),      # yarı yarıya karışık
}


@dataclass
class Copy:
    """Eğitim verisinin bir kopyası: GenImage alt kümesi + yeni veri."""
    genimage: np.ndarray
    genimage_y: np.ndarray
    new: np.ndarray
    new_y: np.ndarray
    new_source: np.ndarray


def _mix_views(X, views, names, seed):
    """Görünüm bir ise onu, iki ise görüntü başına rastgele birini alır."""
    out = np.array(X[:, views.index(names[0])])
    if len(names) == 2:
        use_second = np.random.default_rng(seed).random(len(out)) < .5
        out[use_second] = X[use_second][:, views.index(names[1])]
    return out


def load_new_data():
    """OpenFake + FODB eğitim görüntüleri (dışarıda bırakılanlar çıkarılmış)."""
    of_X, views, of_rows = load_set("openfake_train")
    fodb_X, fodb_views, fodb_rows = load_set("fodb_train")
    if views != fodb_views:
        raise ValueError("Telefon ve eğitim görünümleri uyuşmuyor.")
    excluded = RESULTS / "excluded_keys.json"
    excluded = set(json.loads(excluded.read_text(encoding="utf-8"))) if excluded.exists() else set()
    keep = ~pd.Series(np.r_[of_rows.key.values, fodb_rows.key.values]).isin(excluded).values
    y = np.r_[of_rows.y.values, fodb_rows.y.values]
    source = np.r_[of_rows.source.values, np.full(len(fodb_rows), "fodb")]
    X = np.concatenate([of_X, fodb_X])
    return X, views, y, source, keep


def load_arm(arm):
    """Kolun eğitim kopyaları (Copy listesi)."""
    rows = pd.read_csv(RESULTS / "genimage_64k.csv")
    X, views, y, source, keep = load_new_data()

    def make(genimage, new):
        return Copy(genimage, rows.y.values, new[keep], y[keep], source[keep])

    copies = [make(MainFeatures("jpeg_only/train_v2")[rows.ix.values], X[:, views.index("jpeg")])]
    if ARMS[arm]:
        g_X, g_views, _ = load_set("genimage_64k")
        copies.append(make(_mix_views(g_X, g_views, ARMS[arm], seed=11), _mix_views(X, views, ARMS[arm], seed=12)))
    return copies


def new_data_weights(y, source, phi, n_genimage):
    """Yeni veri iki sınıfta eşit; toplamı GenImage kopyasının phi katı. FODB fotoğrafları iki kat ağırlıklı."""
    w = np.where(source == "fodb", FODB_WEIGHT, 1.)
    for c in (0, 1):
        w[y == c] *= phi * n_genimage / 2 / w[y == c].sum()
    return w


def stack(copies, phi):
    """Kopyaları eğitim dizilerine çevirir: (X float32, y, ağırlık)."""
    n = len(copies[0].genimage_y)
    X = np.concatenate([np.asarray(part, np.float32) for c in copies for part in (c.genimage, c.new)])
    y = np.concatenate([part for c in copies for part in (c.genimage_y, c.new_y)])
    return X, y, stack_weights(copies, phi, n)


def stack_weights(copies, phi, n):
    k = len(copies)
    return np.concatenate([
        part for c in copies
        for part in (np.full(n, (1 - phi) / k), new_data_weights(c.new_y, c.new_source, phi, n) / k)])


def new_run_dir(folder):
    """Kayıt varsa aynı dizinde numaralı bir alt klasör ayırır."""
    for i in itertools.count():
        path = folder if i == 0 else folder / f"run_{i:03d}"
        try:
            path.mkdir(parents=True)
        except FileExistsError:
            if not path.is_dir():
                raise
            continue
        print(f"Sonuç klasörü: {path}")
        return path
