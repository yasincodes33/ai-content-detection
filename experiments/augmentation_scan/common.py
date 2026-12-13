"""Artırma taramasının ortak parçaları (§8.34): kümeler, koşul sırası, skor okuma, ölçütler.

Kümeler: genimage_dev (üretken model × sınıf başına 100), openfake_dev (G7-D'nin OpenFake görüntüleri),
genimage_fit (eğitim; model × sınıf başına 500). Her küme için iki tür özellik: conditions (sınama) ve train (artırma).
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.config import ROOT, load_config

PATHS = load_config()["paths"]
FEATURES = PATHS["features"] / "aug_scan"
RESULTS = PATHS["results"] / "aug_scan"
MAIN_FEATURES = PATHS["features"] / "dinov3_l16" / "rc256"
GENERATORS = ("adm", "biggan", "glide", "midjourney", "sd14", "sd15", "vqdm", "wukong")
KEYS = ("L18_avg", "L23_avg", "L24_avg")
FOLDS = 8
SUFFIX = os.environ.get("SUFFIX", "")       # farklı C / ağırlık koşularını ayırır


def load(name, kind, images_only=False):
    """(özellikler [n, görünüm, 3072], görünüm adları, satırlar)"""
    stem = FEATURES / f"{name}__{kind}"
    info = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
    X = None if images_only else np.load(f"{stem}.npy", mmap_mode="r")
    return X, info["names"], pd.read_csv(f"{stem}.csv")


def score_file(candidate):
    return FEATURES / f"scores_{candidate}{SUFFIX}.npz"


def placements(pos, neg):
    """DeLong bileşenleri; ikisinin de ortalaması AUC'dir."""
    ranks, m, n = rankdata(np.r_[pos, neg]), len(pos), len(neg)
    return (ranks[:m] - rankdata(pos)) / n, 1 - (ranks[m:] - rankdata(neg)) / m


@dataclass
class Scan:
    """Taramanın sabitleri: koşul adları ve iki geliştirme kümesinin etiketleri."""
    names: list
    y1: np.ndarray                  # genimage_dev
    generator: np.ndarray
    profile: np.ndarray             # Q96 4:4:4 olmayan gerçekler (dosya biçimi kısayolu denetimi)
    y2: np.ndarray                  # openfake_dev
    kind: np.ndarray                # image | video

    @classmethod
    def open(cls):
        _, names, r1 = load("genimage_dev", "conditions", images_only=True)
        _, _, r2 = load("openfake_dev", "conditions", images_only=True)
        types = pd.read_csv(PATHS["results"] / "g3w" / "reddit_dev.csv").set_index("row_id").type
        y1 = r1.label.values
        profile = ((r1.quality != 96) | (r1.subsampling != "4:4:4")).values & (y1 == 0)
        return cls(names, y1, r1.generator.values, profile, r2.label.values, r2.stem.map(types).values)

    def read(self, candidate):
        z = np.load(score_file(candidate))
        return z["genimage"], z["openfake"], z["fold"]

    def components(self, candidate):
        """Koşul başına AUC'ler, DeLong bileşenleri ve sabit eşikli oranlar."""
        s1, s2, fold = self.read(candidate)
        n, real1 = len(self.names), np.where(self.y1 == 0)[0]
        auc1, auc2 = np.zeros((n, FOLDS)), np.zeros((n, FOLDS))
        pos1, neg1 = np.zeros((len(s1), n)), np.zeros((len(s1), n))
        pos2, neg2 = np.zeros((len(s2), n)), np.zeros((len(s2), n))
        for k, gen in enumerate(GENERATORS):
            fake1 = np.where((self.y1 == 1) & (self.generator == gen))[0]
            fake2 = np.where((self.y2 == 1) & (fold == k))[0]
            real2 = np.where((self.y2 == 0) & (fold == k))[0]
            for j in range(n):
                p, q = placements(s1[fake1, j, k], s1[real1, j, k])
                auc1[j, k], pos1[fake1, j] = p.mean(), p
                neg1[real1, j] += q / FOLDS
                p, q = placements(s2[fake2, j], s2[real2, j])
                auc2[j, k], pos2[fake2, j], neg2[real2, j] = p.mean(), p, q
        t1 = np.array([np.quantile(s1[real1, 0, k], .95) for k in range(FOLDS)])
        t2 = np.quantile(s2[self.y2 == 0, 0], .90)
        still, video = (self.y2 == 1) & (self.kind == "image"), (self.y2 == 1) & (self.kind == "video")
        catch1 = [(s1[(self.y1 == 1) & (self.generator == g)][:, :, k] >= t1[k]).mean(0)
                  for k, g in enumerate(GENERATORS)]
        return dict(
            auc1=auc1.mean(1), auc2=auc2.mean(1), score=.5 * auc1.mean() + .5 * auc2.mean(),
            parts=(pos1.mean(1), neg1.mean(1), pos2.mean(1), neg2.mean(1)),
            profile_fa=np.mean([(s1[self.profile, 0, k] >= t1[k]).mean() for k in range(FOLDS)]),
            fa1=np.mean([(s1[real1][:, :, k] >= t1[k]).mean(0) for k in range(FOLDS)], 0), catch1=np.mean(catch1, 0),
            fa2=(s2[self.y2 == 0] >= t2).mean(0), still=(s2[still] >= t2).mean(0), video=(s2[video] >= t2).mean(0))

    def difference(self, a, b):
        """Birleşik skor farkı ve standart hatası (aynı görüntüler)."""
        masks = (self.y1 == 1, self.y1 == 0, self.y2 == 1, self.y2 == 0)
        var = .25 * sum((x - y)[m].var(ddof=1) / m.sum() for x, y, m in zip(a["parts"], b["parts"], masks))
        return a["score"] - b["score"], np.sqrt(var)
