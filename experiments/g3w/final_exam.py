"""Büyük sınav (§8.36, §8.38): TEK SEFER koşulur. Üç model yan yana: G3, G3-W, G3-W2 (güncel site).

    python -I experiments/g3w/final_exam.py dry_run                     # yalnız geliştirme verisi; kod denetimi
    python -I experiments/g3w/final_exam.py exam S1 S3 S4 S5 S6 S7 S8 S9
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001
import itertools
import hashlib  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.g3w.g4_signal import G4Signal  # noqa: E402
from src.models.mlp import load_ensemble  # noqa: E402

REAL, UNSURE, AI = 0, 1, 2
G3, G4, G3W, G3W2 = 0, 1, 2, 3      # skor tablosunun sütunları
MODELS = {"g3": G3, "g3w": G3W, "g3w2": G3W2}
ZONES = ("real", "unsure", "ai")
SIZE_BINS = ((0, 512), (512, 1024), (1024, 2048), (2048, 10 ** 6))
MIN_GROUP = 20
TEST_ROWS = 99_989
NO_G4 = -99.
R = E.RESULTS.parent


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def wilson(k, n, z=1.96):
    """Oranın %95 Wilson aralığı (yüzde)."""
    if n == 0:
        return 0, 0
    p, d = k / n, 1 + z * z / n
    center, half = p + z * z / 2 / n, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return 100 * (center - half) / d, 100 * (center + half) / d


def frozen(params, zones):
    """Dondurulan modelin sınırları; dosya sonradan değişmişse durur."""
    zones = read_json(E.RESULTS / zones)
    digest = hashlib.sha256((E.RESULTS / params).read_bytes()).hexdigest()
    if digest != zones["sha256"]:
        raise ValueError(f"{params} dondurulduktan sonra değişmiş")
    return zones


class Models:
    """Üç modelin skorları (sütunlar: G3, G4, G3W, G3W2) ve kararları."""

    def __init__(self):
        self.zones_g3w = frozen("params_g3w.npz", "zones_g3w.json")
        self.zones_g3w2 = frozen("params_g3w2.npz", "zones_g3w2.json")
        self.g3, self.g3w = E.load_linear(E.G3_PARAMS), E.load_linear(E.RESULTS / "params_g3w.npz")
        self.g3w2, self.g4 = load_ensemble(E.RESULTS / "params_g3w2.npz"), G4Signal()
        self.zones_g3 = read_json(R / "g7" / "calibrators.json")["g3"]["zones"]["0.01"]
        self.t4 = read_json(R / "g7b" / "thresholds.json")["G"]["0.02"]["t4"]

    def score(self, X, with_g4=True):
        out = []
        for i in range(0, len(X), 4096):
            x = np.asarray(X[i:i + 4096], np.float64)
            s4 = self.g4(x) if with_g4 else np.full(len(x), NO_G4)
            out.append(np.c_[x @ self.g3[0] + self.g3[1], s4, x @ self.g3w[0] + self.g3w[1], self.g3w2(x)])
        return np.concatenate(out)

    def zones(self, s):
        """Model adı → görüntü başına karar."""
        says_real = (s[:, G3] <= self.zones_g3["a"]) & ~(s[:, G4] >= self.t4)
        out = {"g3": np.where(s[:, G3] >= self.zones_g3["b"], AI, np.where(says_real, REAL, UNSURE))}
        for name, limits in (("g3w", self.zones_g3w), ("g3w2", self.zones_g3w2)):
            x = s[:, MODELS[name]]
            out[name] = np.where(x >= limits["upper"], AI, np.where(x <= limits["lower"], REAL, UNSURE))
        return out


class Report:
    """Ekrana yazar, satırları sonuç tablosu için biriktirir."""

    def __init__(self, models):
        self.models, self.rows = models, []

    def rates(self, exam_set, group, s):
        n, row, text = len(s), dict(set=exam_set, group=group, n=len(s)), []
        for name, zones in self.models.zones(s).items():
            share = [100 * (zones == z).mean() for z in (REAL, UNSURE, AI)]
            row |= {f"{name}_{z}": round(v, 3) for z, v in zip(ZONES, share)}
            low, high = wilson((zones == AI).sum(), n)
            row |= {f"{name}_ai_low": round(low, 3), f"{name}_ai_high": round(high, 3)}
            text.append(f"{name} {' / '.join(f'{v:.1f}' for v in share)} (YZ %GA {low:.1f}–{high:.1f})")
        print(f"   {group:26s} n {n:6d} | {' | '.join(text)}", flush=True)
        self.rows.append(row)

    def auc(self, exam_set, title, ai, real):
        parts = {name: E.placements(ai[:, c], real[:, c]) for name, c in MODELS.items()}
        auc = {name: p[0].mean() for name, p in parts.items()}
        row = dict(set=exam_set, group=f"AUC {title}", n=len(ai) + len(real),
                   **{f"auc_{name}": round(100 * v, 3) for name, v in auc.items()})
        text = " → ".join(f"{name} {100 * v:.2f}" for name, v in auc.items())
        for old in ("g3", "g3w"):
            (new_p, new_n), (old_p, old_n) = parts["g3w2"], parts[old]
            se = np.sqrt((new_p - old_p).var(ddof=1) / len(ai) + (new_n - old_n).var(ddof=1) / len(real))
            diff = auc["g3w2"] - auc[old]
            row |= {f"diff_{old}": round(100 * diff, 3), f"diff_{old}_se": round(100 * se, 3)}
            text += f"; g3w2 − {old} {E.ci_text(diff, se)}"
        print(f"   AUC {title:40s} {text}", flush=True)
        self.rows.append(row)
        return [auc[name] for name in MODELS]

    def balanced(self, exam_set, title, ai, real):
        zones_ai, zones_real = self.models.zones(ai), self.models.zones(real)
        acc = {m: 50 * ((zones_ai[m] == AI).mean() + 1 - (zones_real[m] == AI).mean()) for m in MODELS}
        print(f"   dengeli doğruluk ({title}): " + " → ".join(f"{m} {v:.1f}" for m, v in acc.items()))
        self.rows.append(dict(set=exam_set, group=f"balanced {title}",
                              **{f"{m}_ai": round(v, 3) for m, v in acc.items()}))

    def by_size(self, exam_set, name, s, short_side):
        for low, high in SIZE_BINS:
            m = (short_side >= low) & (short_side < high)
            if m.sum() >= MIN_GROUP:
                self.rates(exam_set, f"{name} {low}–{high if high < 10 ** 6 else '∞'}", s[m])

    def mean_auc(self, exam_set, results):
        mean = dict(zip(MODELS, 100 * np.mean(results, 0)))
        print(f"   ortalama AUC ({len(results)}): " + " → ".join(f"{m} {v:.2f}" for m, v in mean.items()))
        self.rows.append(dict(set=exam_set, group="mean AUC", **{f"auc_{m}": v for m, v in mean.items()}))

    def save(self):
        """İlk iki dosya adını koru, sonraki koşuları numaralandır."""
        table = pd.DataFrame(self.rows)
        for run in itertools.count(1):
            suffix = {1: "", 2: "_extra"}.get(run, f"_{run:03d}")
            path = E.RESULTS / f"exam_results{suffix}.csv"
            try:
                table.to_csv(path, index=False, mode="x")
            except FileExistsError:
                continue
            print(f"Sonuç dosyası: {path}")
            return path


class Exam:
    def __init__(self):
        self.models = Models()
        self.out = Report(self.models)

    def set_scores(self, name, view=0):
        X, _, rows = E.load_set(name)
        return self.models.score(X[:, view]), rows

    def main_scores(self, folder, columns=None, **options):
        rows = pd.read_csv(E.MAIN_FEATURES / folder / "rows.csv", usecols=columns)
        return self.models.score(E.MainFeatures(folder), **options), rows

    def S1(self):
        """Kendi 60 fotoğraf."""
        s, _ = self.set_scores("own60")
        self.out.rates("S1", "kendi 60 fotoğraf", s)
        print("   YZ denen:", {m: int((z == AI).sum()) for m, z in self.models.zones(s).items()})

    def S3(self):
        """OpenFake core test."""
        s, rows = self.set_scores("openfake_test")
        src, short = rows.source.values, rows.short_side.values
        still, video = src == "openfake_still", src == "openfake_video"
        docci, imagenet = src == "docci", src == "imagenet"
        for name in ("docci", "imagenet", "openfake_still", "openfake_video"):
            self.out.rates("S3", name, s[src == name])
        self.out.auc("S3", "DOCCI / duran YZ", s[still], s[docci])
        self.out.auc("S3", "DOCCI / video karesi", s[video], s[docci])
        self.out.auc("S3", "ImageNet / duran YZ", s[still], s[imagenet])
        same = (short >= 1024) & (short < 2048)
        self.out.auc("S3", "eş boyut 1.024–2.048 (DOCCI / duran)", s[still & same], s[docci & same])
        self.out.auc("S3", "yalnız JPEG (DOCCI / duran)", s[still & (rows.fmt == "JPEG").values], s[docci])
        for model, n in rows[still].model.value_counts().items():
            if n >= MIN_GROUP:
                self.out.rates("S3", f"YZ {model}", s[still & (rows.model == model).values])
        for name in ("docci", "openfake_still"):
            self.out.by_size("S3", name, s[src == name], short[src == name])

    def S4(self):
        """FODB: eğitimde hiç görülmeyen telefonlar."""
        s, rows = self.set_scores("fodb_test")
        self.out.rates("S4", "FODB sınav telefonları", s)
        for column in ("source", "phone"):
            for value in sorted(rows[column].unique()):
                self.out.rates("S4", value, s[(rows[column] == value).values])

    def S5(self):
        """WildAIGC-Bench."""
        s, rows = self.main_scores("clean/wildaigc")
        sizes = pd.read_csv(E.SPLITS / "g7c_wildaigc.csv").set_index("path")
        short, y = sizes.loc[rows.path].kisa_kenar.values, rows.label.values
        real, ai = y == 0, y == 1
        self.out.rates("S5", "WildAIGC gerçek", s[real])
        self.out.rates("S5", "WildAIGC YZ", s[ai])
        self.out.auc("S5", "WildAIGC", s[ai], s[real])
        self.out.balanced("S5", "WildAIGC", s[ai], s[real])
        print(f"   yalnız boyutla AUC {100 * E.roc_auc_score(y, -short):.2f}")
        for name, m in (("gerçek", real), ("YZ", ai)):
            self.out.by_size("S5", name, s[m], short[m])
        for low, high in ((0, 768), (768, 1280), (1280, 10 ** 6)):
            m = (short >= low) & (short < high)
            self.out.auc("S5", f"kısa kenar {low}–{high}", s[m & ai], s[m & real])

    def S6(self):
        """GenImage resmî test."""
        s, rows = self.main_scores("clean/test_official", ["generator", "label"])
        real, ai = (rows.label == 0).values, (rows.label == 1).values
        self.out.rates("S6", "resmî test gerçek", s[real])
        self.out.rates("S6", "resmî test YZ", s[ai])
        self.out.auc("S6", "GenImage resmî test (havuz)", s[ai], s[real])
        pairs = []
        for gen in sorted(rows.generator.unique()):
            m = (rows.generator == gen).values
            pairs.append(self.out.auc("S6", gen, s[m & ai], s[m & real]))
        self.out.mean_auc("S6", pairs)

    def S7(self):
        """COCOAI."""
        s, rows = self.main_scores("clean/cocoai_test", ["generator", "label"])
        real = (rows.label == 0).values
        self.out.rates("S7", "COCO gerçek", s[real])
        pairs = []
        for gen in sorted(rows.generator[rows.label == 1].unique()):
            m = (rows.generator == gen).values
            self.out.rates("S7", gen, s[m])
            pairs.append(self.out.auc("S7", gen, s[m], s[real]))
        self.out.mean_auc("S7", pairs)

    def S8(self):
        """G6 bozulmaları. Önce G3 skorları kayıtlı sonuçlarla karşılaştırılır."""
        y = pd.read_csv(E.MAIN_FEATURES / "clean" / "test_official" / "rows.csv", usecols=["label"]).label.values
        saved, pairs = np.load(R / "g6" / "scores.npz"), []
        views = ["clean"] + sorted(k.removeprefix("g3__") for k in saved.files if k.startswith("g3__g6_"))
        for view in views:
            s = self.models.score(E.MainFeatures(f"{view}/test_official"), with_g4=False)
            if not np.abs(s[:, G3] - saved[f"g3__{view}"]).max() < .01:
                raise ValueError(f"{view}: G3 skorları kayıtla uyuşmuyor.")
            result = self.out.auc("S8", view, s[y == 1], s[y == 0])
            if view != "clean":
                pairs.append(result)
        self.out.mean_auc("S8", pairs)

    def S9(self):
        """Ekim 2026'nın en yeni üretken modelleri (özgün dosyalar ve sosyal medya kopyaları)."""
        s, rows = self.set_scores("frontier_test")
        src, y = rows.source.values, rows.y.values
        for variant in ("original", "whatsapp", "instagram", "reshared"):
            real, ai = (src == variant) & (y == 0), (src == variant) & (y == 1)
            self.out.rates("S9", f"{variant} gerçek", s[real])
            self.out.rates("S9", f"{variant} YZ", s[ai])
            self.out.auc("S9", variant, s[ai], s[real])
            self.out.balanced("S9", variant, s[ai], s[real])
        for model in sorted(set(rows.model[y == 1])):
            self.out.rates("S9", f"YZ {model} (dört kopya)", s[(rows.model == model).values])

    def dry_run(self):
        """Yalnız geliştirme verisi: kod çalışıyor mu?"""
        s, rows = self.set_scores("reddit_dev")
        src = rows.source.values
        real, still = src == "reddit_real", src == "reddit_still"
        for name in sorted(set(src)):
            self.out.rates("dev", name, s[src == name])
        self.out.auc("dev", "duran", s[still], s[real])
        self.out.balanced("dev", "duran", s[still], s[real])
        self.out.by_size("dev", "gerçek", s[real], rows.short_side.values[real])
        if len(E.MainFeatures("clean/test_official")) != TEST_ROWS:
            raise ValueError("Resmî sınavın satır sayısı uyuşmuyor.")


def main(mode, sections):
    sys.stdout.reconfigure(encoding="utf-8")
    if mode not in ("exam", "dry_run"):
        raise ValueError("Kip exam veya dry_run olmalı.")
    available = {"S1", "S3", "S4", "S5", "S6", "S7", "S8", "S9"}
    if mode == "exam" and (not sections or not set(sections) <= available):
        raise ValueError("Mevcut sınav bölümlerinden en az birini belirtin (S1, S3–S9).")
    exam = Exam()
    if mode == "dry_run":
        exam.dry_run()
        return
    print("gerçek / kararsız / yapay zekâ (%)")
    for section in sections:
        print(f"\n{section}", flush=True)
        getattr(exam, section)()
    exam.out.save()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
