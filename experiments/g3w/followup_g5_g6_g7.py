"""§8.49: G5, G6 ve G7'nin G3-W2 için ölçülmemiş parçaları. TEK SEFER koşulur; beklentiler notlarda önceden yazıldı.

G3 (araştırma zincirinin modeli; kalibre eşik) ve G3-W2 (site; üç bölge) aynı görüntülerde yan yana:
    G6  resmî test × (temiz + 33 bozulma): karar oranları
    T1  resmî test × (boş karıştırma + 128 / 64 / 32 / 16 px yama karıştırma)
    T2  1.000 gerçek / VAE çifti × 14 ton eşitleme görünümü (§8.25)
    G7  olasılığın kalibrasyonu: val_rest, OpenFake testi, FODB sınavı, WildAIGC, frontier, COCOAI
    G5  (b) ölçek eşleştirmeli COCOAI; (a) ile üretken model başına AUC farkı
Yalnız kayıtlı özellikler okunur; model, sınırlar ve olasılık doğrusu değişmez.

    python -I experiments/g3w/followup_g5_g6_g7.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.g3w.final_exam import frozen, read_json  # noqa: E402
from src.models.mlp import load_ensemble  # noqa: E402

OUT = E.RESULTS / "followup"
R = E.RESULTS.parent
REAL, UNSURE, AI = 0, 1, 2
B, SEED, BINS = 1000, 0, 15
T1_VIEWS = ["t1_id", "t1_ps128", "t1_ps64", "t1_ps32", "t1_ps16"]
# G3'te eşik sorunu çıkan görünümler (§8.23 kural 3) ve hatanın yönü: gerçeğe "sahte" mi, sahteye "gerçek" mi
G3_THRESHOLD_VIEWS = {"g6_blur2": "real", "g6_webp75": "real", "g6_webp50": "real",
                      "g6_scale0p25": "real", "g6_noise0p01": "ai", "t1_ps64": "real"}
# Görüntü başına göstergeler; oranlar bunların ortalaması
COLUMNS = ["g3w2_real", "g3w2_unsure", "g3w2_ai", "g3_ai", "g3w2_changed", "g3w2_crossed", "g3_flipped"]
LABELS = {0: "real", 1: "ai"}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def interval(boot):
    """Bootstrap çekilişlerinden %95 yüzdelik aralık."""
    return np.percentile(boot, [2.5, 97.5], axis=0)


class Models:
    """G3 (doğrusal; kalibre eşik; olasılık σ(s / T), §8.27) ve G3-W2 (5 ağ; üç bölge; sitedeki olasılık)."""

    def __init__(self):
        zones = frozen("params_g3w2.npz", "zones_g3w2.json")
        self.lower, self.upper = zones["lower"], zones["upper"]
        self.slope, self.intercept = zones["probability"]["slope"], zones["probability"]["intercept"]
        self.g3w2 = load_ensemble(E.RESULTS / "params_g3w2.npz")
        self.w, self.b = E.load_linear(E.G3_PARAMS)
        g3 = read_json(R / "g7" / "calibrators.json")["g3"]
        self.threshold, self.temperature = g3["thr0"], g3["T"]

    def score(self, X):
        """Özellikler → skor sütunları (G3, G3-W2); büyük sınavla aynı yol."""
        out = []
        for i in range(0, len(X), 8192):
            x = np.asarray(X[i:i + 8192], np.float64)
            out.append(np.c_[x @ self.w + self.b, self.g3w2(x)])
        return np.concatenate(out)

    def zone(self, s):
        """G3-W2 skoru → karar (gerçek / kararsız / yapay zekâ)."""
        return np.where(s >= self.upper, AI, np.where(s <= self.lower, REAL, UNSURE))

    def probability(self, s):
        """Skor sütunları → yapay zekâ olasılığı sütunları (G3, G3-W2)."""
        return np.c_[sigmoid(s[:, 0] / self.temperature), sigmoid(self.slope * s[:, 1] + self.intercept)]


class StrataBootstrap:
    """Katman içinde yerine koyarak B çekiliş (tohum 0). Çekilişler ağırlık matrisi olarak saklanır;
    böylece her görünümde aynı görüntüler çekilir ve farklar eşleştirilmiş olur."""

    def __init__(self, strata):
        rng = np.random.default_rng(SEED)
        self.parts = []
        for key in sorted(set(strata)):
            idx = np.flatnonzero(strata == key)
            draws = rng.integers(0, len(idx), (B, len(idx)))
            counts = np.stack([np.bincount(d, minlength=len(idx)) for d in draws]).astype(np.float32)
            self.parts.append((key, idx, counts / len(idx)))

    def means(self, x):
        """x [n, k] → {katman: (nokta [k], çekilişler [B, k])}."""
        return {key: (x[idx].mean(0), w @ x[idx]) for key, idx, w in self.parts}


def label_mean(means, label):
    """Bir sınıfın sekiz üretken model klasörünün eşit ağırlıklı ortalaması (G6 raporundaki ort8)."""
    parts = [v for key, v in means.items() if key.split("|")[0] == str(label)]
    return np.mean([p for p, _ in parts], 0), np.mean([b for _, b in parts], 0)


def mean_auc(s, rows):
    """Üretken model klasörü başına AUC'lerin ortalaması (ort8)."""
    return np.mean([E.roc_auc_score(g.label, s[g.index]) for _, g in rows.groupby("generator")])


# --- G6 ve T1: resmî testin görünümleri ---

def indicators(models, s, clean):
    zone, zone0 = models.zone(s[:, 1]), models.zone(clean[:, 1])
    g3, g3_clean = s[:, 0] >= models.threshold, clean[:, 0] >= models.threshold
    crossed = ((zone == AI) & (zone0 == REAL)) | ((zone == REAL) & (zone0 == AI))
    return np.c_[zone == REAL, zone == UNSURE, zone == AI, g3, zone != zone0, crossed, g3 != g3_clean].astype(np.float32)


def test_views(models, checks, destination):
    rows = pd.read_csv(E.MAIN_FEATURES / "clean/test_official/rows.csv", usecols=["generator", "label", "path"])
    saved = np.load(R / "g6" / "scores.npz")
    exam = pd.read_csv(E.RESULTS / "exam_results.csv").query("set == 'S8'").set_index("group")
    views = ["clean"] + sorted(k.removeprefix("g3__") for k in saved.files if k.startswith("g3__g6_")) + T1_VIEWS
    boot = StrataBootstrap((rows.label.astype(str) + "|" + rows.generator).values)
    y = rows.label.values
    out, cells, scores, clean = [], [], {}, None
    for view in views:
        folder = f"{view}/test_official"
        paths = pd.read_csv(E.MAIN_FEATURES / folder / "rows.csv", usecols=["path"]).path.values
        if not np.array_equal(paths, rows.path.values):
            raise ValueError(f"{view}: satır sırası temizle aynı değil")
        s = models.score(E.MainFeatures(folder))
        clean = s if clean is None else clean
        scores[view] = s
        # Sağlama (ii): G3 skorları G6'nın kayıtlı skorlarıyla aynı
        gap = float(np.abs(s[:, 0] - saved[f"g3__{view}"]).max())
        checks.setdefault("g3_vs_saved_max", {})[view] = gap
        if not (gap < 1e-3):
            raise ValueError(f"{view}: G3 skoru kayıtlıdan farklı ({gap})")
        # Sağlama (i): G3-W2'nin AUC'si büyük sınavın S8 satırıyla aynı
        auc_pooled = E.roc_auc_score(y, s[:, 1])
        if f"AUC {view}" in exam.index:
            gap = abs(100 * auc_pooled - exam.loc[f"AUC {view}", "auc_g3w2"])
            checks.setdefault("g3w2_auc_vs_exam", {})[view] = gap
            if not (gap < 1e-3):
                raise ValueError(f"{view}: G3-W2 AUC'si sınavdakinden farklı ({gap})")
        means = boot.means(indicators(models, s, clean))
        if view == "clean":
            clean_means = means
        auc = {"auc_g3": mean_auc(s[:, 0], rows), "auc_g3w2": mean_auc(s[:, 1], rows)}
        for label, name in LABELS.items():
            point, draws = label_mean(means, label)
            _, clean_draws = label_mean(clean_means, label)
            row = dict(view=view, label=name, n=int((y == label).sum()), **auc)
            for j, column in enumerate(COLUMNS):
                low, high = interval(draws[:, j])
                row |= {column: point[j], f"{column}_lo": low, f"{column}_hi": high}
                if j < 4:
                    low, high = interval(draws[:, j] - clean_draws[:, j])
                    row |= {f"d_{column}": point[j] - label_mean(clean_means, label)[0][j],
                            f"d_{column}_lo": low, f"d_{column}_hi": high}
            # Hatalı karar: gerçekte "yapay zekâ", sahtede "gerçek"; G3-W2 − G3 (eşleştirilmiş)
            if label == 0:
                error_w2, error_g3 = draws[:, 2], draws[:, 3]
                row |= {"g3w2_error": point[2], "g3_error": point[3]}
            else:
                error_w2, error_g3 = draws[:, 0], 1 - draws[:, 3]
                row |= {"g3w2_error": point[0], "g3_error": 1 - point[3]}
            low, high = interval(error_w2 - error_g3)
            row |= {"error_diff": row["g3w2_error"] - row["g3_error"], "error_diff_lo": low, "error_diff_hi": high}
            out.append(row)
        for key, (point, _) in means.items():
            label, generator = key.split("|")
            cells.append(dict(view=view, generator=generator, label=LABELS[int(label)],
                              **{c: point[j] for j, c in enumerate(COLUMNS)}))
        real = out[-2]
        print(f"   {view:16s} AUC ort8 g3 {100 * auc['auc_g3']:6.2f} g3w2 {100 * auc['auc_g3w2']:6.2f} | gerçeğe YZ:"
              f" g3 {100 * real['g3_ai']:5.1f} g3w2 {100 * real['g3w2_ai']:5.1f} (kararsız {100 * real['g3w2_unsure']:4.1f})"
              f" | sahteyi yakalama: g3 {100 * out[-1]['g3_ai']:5.1f} g3w2 {100 * out[-1]['g3w2_ai']:5.1f}", flush=True)
    # Sağlama (iii): boş karıştırma temizle aynı
    gap = float(np.abs(scores["t1_id"][:, 1] - scores["clean"][:, 1]).max())
    checks["t1_id_vs_clean_max"] = gap
    if not (gap < 1e-4):
        raise ValueError(f"boş karıştırma temizden farklı ({gap})")
    np.savez(destination / "scores_test_views.npz",
             **{f"{m}__{v}": s[:, j].astype(np.float32) for v, s in scores.items() for j, m in enumerate(("g3", "g3w2"))})
    pd.DataFrame(out).to_csv(destination / "g6_t1.csv", index=False)
    pd.DataFrame(cells).to_csv(destination / "g6_t1_cells.csv", index=False)
    return pd.DataFrame(out).set_index(["view", "label"])


# --- T2: ton eşitleme ---

def t2(models, destination):
    rows = pd.read_csv(E.MAIN_FEATURES / "clean/t2/rows.csv", usecols=["generator", "cls", "stem"])
    rows["key"] = rows.generator + "/" + rows.stem
    s = models.score(E.MainFeatures("clean/t2"))
    views = list(dict.fromkeys(rows.cls))
    index = {v: rows[rows.cls == v].sort_values("key").index.values for v in views}
    keys = rows.key.values[index["R"]]
    if not (all((rows.key.values[index[v]] == keys).all() for v in views)):
        raise ValueError("T2 görünümleri aynı çiftleri içermiyor")
    # Klasör tabakalı çekilişler (§8.25): her satır, 1.000 çiftin yeniden çekilmiş sırası
    rng, folders, blocks = np.random.default_rng(SEED), rows.generator.values[index["R"]], []
    for folder in sorted(set(folders)):
        pos = np.flatnonzero(folders == folder)
        blocks.append(pos[rng.integers(0, len(pos), (B, len(pos)))])
    draws = np.concatenate(blocks, 1)
    table, rates, points = [], {}, {}
    for v in views:
        sv, sr = s[index[v]], s[index["R"]]
        flags = {"g3": sv[:, 0] >= models.threshold, "g3w2": models.zone(sv[:, 1]) == AI}
        for j, model in enumerate(("g3", "g3w2")):
            ai = flags[model].astype(float)
            rates[v, model], points[v, model] = ai[draws].mean(1), ai.mean()
            auc_draws = [E.placements(sv[d, j], sr[d, j])[0].mean() for d in draws]
            row = dict(view=v, model=model, ai=ai.mean(), ai_lo=interval(rates[v, model])[0],
                       ai_hi=interval(rates[v, model])[1], median_score=float(np.median(sv[:, j])),
                       auc_vs_R=E.placements(sv[:, j], sr[:, j])[0].mean())
            row["auc_lo"], row["auc_hi"] = interval(np.array(auc_draws))
            if model == "g3w2":
                zone = models.zone(sv[:, 1])
                row |= {"unsure": (zone == UNSURE).mean(), "real": (zone == REAL).mean()}
            table.append(row)
    pd.DataFrame(table).to_csv(destination / "t2.csv", index=False)
    diffs = []
    for a, b in (("F_kanal", "F"), ("F_b16", "R_b16F"), ("R_kanalF", "R"), ("R_b16F", "R")):
        for model in ("g3", "g3w2"):
            low, high = interval(rates[a, model] - rates[b, model])
            diffs.append(dict(comparison=f"{a} - {b}", model=model, est=points[a, model] - points[b, model],
                              lo=low, hi=high))
    pd.DataFrame(diffs).to_csv(destination / "t2_diffs.csv", index=False)
    table, diffs = pd.DataFrame(table), pd.DataFrame(diffs)
    for model in ("g3", "g3w2"):
        t = table[table.model == model].set_index("view")
        print(f"   T2 {model}: YZ payı " + ", ".join(f"{v} {100 * t.loc[v, 'ai']:.1f}" for v in views)
              + f" | AUC(R, F) {100 * t.loc['F', 'auc_vs_R']:.1f} [{100 * t.loc['F', 'auc_lo']:.1f}; "
              f"{100 * t.loc['F', 'auc_hi']:.1f}]", flush=True)
    return table, diffs


def t2_rules(table, diffs):
    """§8.25 okuma kuralları, G3-W2 için."""
    t = table[table.model == "g3w2"].set_index("view")
    d = diffs[diffs.model == "g3w2"].set_index("comparison")
    rules = {"1_informative": bool(t.loc["F", "auc_lo"] >= .80)}
    lo, hi = d.loc["F_kanal - F", ["lo", "hi"]]
    rules["2_channel_tone"] = ("not decisive" if lo >= -.05 and hi <= .05 else "tone contributes" if hi < -.05
                               else "unclear")
    rules["3_layout_over_colour"] = bool(d.loc["F_b16 - R_b16F", "lo"] > 0)
    rules["4_operation_alone_harmless"] = bool(d.loc["R_kanalF - R", "hi"] <= .05 and d.loc["R_b16F - R", "hi"] <= .05)
    return rules


# --- G7: olasılığın kalibrasyonu ---

def balanced_ece(p, y):
    """İki sınıf eşit ağırlıklı ECE (15 eşit genişlikli aralık): Σ_aralık |Σ w (y − p)|."""
    bins = np.minimum((p * BINS).astype(int), BINS - 1)
    w = np.where(y == 1, .5 / (y == 1).sum(), .5 / (y == 0).sum())
    return np.abs(np.bincount(bins, w * (y - p), BINS)).sum()


def calibration_metrics(p, y):
    real, ai = p[y == 0], p[y == 1]
    out = {"mean_p_real": real.mean() if len(real) else np.nan, "mean_p_ai": ai.mean() if len(ai) else np.nan,
           "real_over_half": (real >= .5).mean() if len(real) else np.nan,
           "ai_under_half": (ai < .5).mean() if len(ai) else np.nan}
    if len(real) and len(ai):
        out |= {"ece": balanced_ece(p, y), "brier": .5 * (real ** 2).mean() + .5 * ((1 - ai) ** 2).mean()}
    return out


def calibration(models, groups, destination):
    rows, curve = [], []
    for name, sub, s, y in groups:
        p = models.probability(s)
        rng, real, ai = np.random.default_rng(SEED), np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        draws = {m: [] for m in ("g3", "g3w2")}
        for _ in range(B):
            idx = np.r_[real[rng.integers(0, len(real), len(real))], ai[rng.integers(0, len(ai), len(ai))]]
            for j, m in enumerate(("g3", "g3w2")):
                draws[m].append(calibration_metrics(p[idx, j], y[idx]))
        for j, m in enumerate(("g3", "g3w2")):
            point, boot = calibration_metrics(p[:, j], y), pd.DataFrame(draws[m])
            row = dict(set=name, group=sub, model=m, n_real=len(real), n_ai=len(ai))
            for k, v in point.items():
                row |= {k: v, f"{k}_lo": interval(boot[k])[0], f"{k}_hi": interval(boot[k])[1]}
            if "ece" in point:
                diff = pd.DataFrame(draws["g3w2"]).ece - pd.DataFrame(draws["g3"]).ece
                row |= {"ece_diff_vs_g3": None} if m == "g3" else \
                    {"ece_diff_vs_g3": row["ece"] - rows[-1]["ece"], "ece_diff_lo": interval(diff)[0],
                     "ece_diff_hi": interval(diff)[1]}
            rows.append(row)
            bins = np.minimum((p[:, j] * BINS).astype(int), BINS - 1)
            for k in range(BINS):
                for label, cls in LABELS.items():
                    cell = (bins == k) & (y == label)
                    curve.append(dict(set=name, group=sub, model=m, bin=k, label=cls, n=int(cell.sum()),
                                      mean_p=p[cell, j].mean() if cell.any() else np.nan))
        text = " | ".join(f"{m}: ECE {100 * r['ece']:.1f}" if "ece" in r
                          else f"{m}: ort. olasılık {100 * r['mean_p_real']:.1f}"
                          for m, r in zip(("g3", "g3w2"), rows[-2:]))
        print(f"   {name:13s} {sub:16s} n {len(real):6d} + {len(ai):6d} | {text} | g3w2 ort. olasılık gerçek "
              f"{100 * rows[-1]['mean_p_real']:.1f} YZ {100 * rows[-1]['mean_p_ai']:.1f}", flush=True)
    pd.DataFrame(rows).to_csv(destination / "calibration.csv", index=False)
    pd.DataFrame(curve).to_csv(destination / "reliability.csv", index=False)
    return pd.DataFrame(rows).set_index(["set", "group", "model"])


def calibration_groups(models, coco_scores, coco_rows):
    """(küme, alt grup, skorlar, y). Hepsi büyük sınavda G3-W2 için zaten bir kez kullanılmış kümeler."""
    groups = []
    # val_rest: GenImage val'inin seçime girmeyen kısmı (§8.27); G3-W2'nin eğitim satırlarıyla ortak görüntü yok
    sel = set(pd.read_csv(E.SPLITS / "v2_val_sel.csv", usecols=["path"]).path)
    parts = []
    for folder in ("clean/val_v2", "clean/val_sd14"):
        rows = pd.read_csv(E.MAIN_FEATURES / folder / "rows.csv", usecols=["generator", "label", "path"])
        keep = ~rows.path.isin(sel).values
        parts.append((models.score(E.MainFeatures(folder))[keep], rows[keep]))
    s, rows = np.concatenate([p[0] for p in parts]), pd.concat([p[1] for p in parts], ignore_index=True)
    if not (len(rows) == 183_862 and (rows.label == 1).sum() == 91_931):
        raise ValueError("val_rest boyutu §8.27'den farklı")
    groups.append(("val_rest", "all", s, rows.label.values))
    for gen in sorted(rows.generator.unique()):
        m = (rows.generator == gen).values
        groups.append(("val_rest", gen, s[m], rows.label.values[m]))
    X, _, rows = E.load_set("openfake_test")
    groups.append(("S3_openfake", "all", models.score(X[:, 0]), rows.y.values))
    X, _, rows = E.load_set("fodb_test")
    groups.append(("S4_fodb", "all", models.score(X[:, 0]), rows.y.values))
    rows = pd.read_csv(E.MAIN_FEATURES / "clean/wildaigc/rows.csv", usecols=["label"])
    groups.append(("S5_wildaigc", "all", models.score(E.MainFeatures("clean/wildaigc")), rows.label.values))
    X, _, rows = E.load_set("frontier_test")
    s = models.score(X[:, 0])
    for variant in ("original", "whatsapp", "instagram", "reshared"):
        m = (rows.source == variant).values
        groups.append(("S9_frontier", variant, s[m], rows.y.values[m]))
    groups.append(("S7_cocoai", "all", coco_scores, coco_rows.label.values))
    real = (coco_rows.label == 0).values
    for gen in sorted(coco_rows.generator[~real].unique()):
        m = real | (coco_rows.generator == gen).values
        groups.append(("S7_cocoai", gen, coco_scores[m], coco_rows.label.values[m]))
    return groups


# --- G5 (b): ölçek eşleştirme ---

def g5b(models, coco_scores, coco_rows, destination):
    rows_b = pd.read_csv(E.MAIN_FEATURES / "clean/cocoai_test_scaled/rows.csv", usecols=["generator", "stem"])
    s_b = models.score(E.MainFeatures("clean/cocoai_test_scaled"))
    real = (coco_rows.label == 0).values
    out = []
    for gen in sorted(rows_b.generator.unique()):
        ia = coco_rows[(coco_rows.generator == gen) & (coco_rows.label == 1)].sort_values("stem")
        ib = rows_b[rows_b.generator == gen].sort_values("stem")
        if not np.array_equal(ia.stem.values, ib.stem.values):
            raise ValueError(f"{gen}: (a) ve (b) aynı görüntüler değil")
        row = dict(generator=gen, n_ai=len(ia), n_real=int(real.sum()))
        for j, m in enumerate(("g3", "g3w2")):
            pa = E.placements(coco_scores[ia.index.values, j], coco_scores[real, j])
            pb = E.placements(s_b[ib.index.values, j], coco_scores[real, j])
            diff = pb[0].mean() - pa[0].mean()
            se = np.sqrt((pb[0] - pa[0]).var(ddof=1) / len(ia) + (pb[1] - pa[1]).var(ddof=1) / real.sum())
            row |= {f"auc_a_{m}": pa[0].mean(), f"auc_b_{m}": pb[0].mean(), f"d_{m}": diff,
                    f"d_{m}_lo": diff - 1.96 * se, f"d_{m}_hi": diff + 1.96 * se}
        out.append(row)
        print(f"   G5 {gen:14s} g3 {100 * row['auc_a_g3']:.2f} → {100 * row['auc_b_g3']:.2f} | g3w2 "
              f"{100 * row['auc_a_g3w2']:.2f} → {100 * row['auc_b_g3w2']:.2f} "
              f"({E.ci_text(row['d_g3w2'], (row['d_g3w2_hi'] - row['d_g3w2']) / 1.96)})", flush=True)
    pd.DataFrame(out).to_csv(destination / "g5b.csv", index=False)
    return pd.DataFrame(out)


# --- Beklentiler (§8.49; nokta tahminiyle değerlendirilir) ---

def expectations(views, t2_diffs, calib, g5):
    clean = views.loc[("clean", "real")]
    better = {v: bool(views.loc[(v, "real" if side == "real" else "ai"), "error_diff"] < 0)
              for v, side in G3_THRESHOLD_VIEWS.items()}
    changed_128 = views.loc[[("t1_ps128", "real"), ("t1_ps128", "ai")], "g3w2_changed"].mean()
    channel = t2_diffs.set_index(["comparison", "model"]).loc[("F_kanal - F", "g3w2"), "est"]
    ece = {k: calib.loc[(k, "all", "g3w2"), "ece"] for k in ("val_rest", "S3_openfake", "S5_wildaigc")}
    result = {
        "b1": dict(held=bool(clean.g3w2_real >= .97 and clean.g3w2_ai <= .01), real=clean.g3w2_real, ai=clean.g3w2_ai),
        "b2": dict(held=sum(better.values()) >= 4, better=better),
        "b3": dict(held=bool(views.loc[("g6_blur5", "real"), "g3w2_ai"] >= .20),
                   value=views.loc[("g6_blur5", "real"), "g3w2_ai"]),
        "b4": dict(held=bool(views.loc[("t1_ps16", "real"), "g3w2_ai"] >= .50 and changed_128 <= .05),
                   ps16_real_ai=views.loc[("t1_ps16", "real"), "g3w2_ai"], ps128_changed=changed_128),
        "b5": dict(held=bool(abs(channel) < .05), value=channel),
        "b6": dict(held=bool(ece["val_rest"] <= .02 and ece["S3_openfake"] <= .05 and ece["S5_wildaigc"] >= .10), **ece),
        "b7": dict(held=bool((g5.d_g3w2.abs() <= .005).all()), **dict(zip(g5.generator, g5.d_g3w2))),
    }
    for k, v in result.items():
        print(f"   {k}: {'tuttu' if v['held'] else 'tutmadı'}  " +
              ", ".join(f"{a}={b:.4f}" if isinstance(b, float) else f"{a}={b}" for a, b in v.items() if a != "held"))
    return result


def main():
    destination = E.new_run_dir(OUT)
    start, checks = time.time(), {}
    models = Models()
    print("G6 ve T1 (resmî test, 39 görünüm):", flush=True)
    views = test_views(models, checks, destination)
    print("T2:", flush=True)
    t2_table, t2_diffs = t2(models, destination)
    rules = t2_rules(t2_table, t2_diffs)
    print("   T2 kuralları (G3-W2):", rules, flush=True)
    coco_rows = pd.read_csv(E.MAIN_FEATURES / "clean/cocoai_test/rows.csv", usecols=["generator", "label", "stem"])
    coco_scores = models.score(E.MainFeatures("clean/cocoai_test"))
    print("G5 (b):", flush=True)
    g5 = g5b(models, coco_scores, coco_rows, destination)
    print("G7 kalibrasyon:", flush=True)
    calib = calibration(models, calibration_groups(models, coco_scores, coco_rows), destination)
    # G7'nin kayıtlı sonucuyla tutarlılık: G3'ün val_rest ECE'si (σ(s / T), havuz = dengeli, çünkü sınıflar eşit)
    saved = pd.read_csv(R / "g7" / "g7_calib.csv").query("group == 'val_rest' and set == 'havuz' and model == 'g3' "
                                                         "and line == 'kaynak' and metric == 'ece'").est.iloc[0]
    checks["g3_val_rest_ece_vs_g7"] = abs(calib.loc[("val_rest", "all", "g3"), "ece"] - saved)
    print("Beklentiler:", flush=True)
    result = expectations(views, t2_diffs, calib, g5)
    summary = dict(checks=checks, t2_rules=rules, expectations=result, seconds=round(time.time() - start))
    (destination / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"Sağlamalar: {json.dumps({k: v for k, v in checks.items() if not isinstance(v, dict)}, default=float)}; "
          f"en büyük G3 farkı {max(checks['g3_vs_saved_max'].values()):.2e}, en büyük AUC farkı "
          f"{max(checks['g3w2_auc_vs_exam'].values()):.2e}. Süre {summary['seconds']} sn.")


if __name__ == "__main__":
    main()
