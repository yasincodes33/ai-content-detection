"""G3-W3'ün eksik ölçümleri: bozulmada site cevapları, WildAIGC boyut kontrolü, paylaşım kopyaları, ölçek, kalibrasyon.

Yalnız kayıtlı özellikler ve sınavın kayıtlı skorları okunur; model ve sınırlar değişmez. Protokol: docs/w3o_protocol.md.

    python experiments/g3w3/w3o_missing_parts.py check   # yalnız G3-W2; kayıtlı sonuçlarını yeniden üretir
    python experiments/g3w3/w3o_missing_parts.py         # iki model, TEK SEFER
Çıktı: results/g3w3/w3o/ (w3o_degradations.csv, w3o_size.csv, w3o_copies.csv, w3o_scale.csv, w3o_calibration.csv, w3o_run.json)
"""
import json
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/g3w3")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from experiments.g3w import common as E  # noqa: E402
from experiments.g3w.followup_g5_g6_g7 import B, SEED, StrataBootstrap, calibration_metrics, interval, label_mean, mean_auc  # noqa: E402
from w3j_exam import MODEL_FILES, file_hash, load_models, score_all  # noqa: E402
from w3m_jury_tests import MEASURES, decisions  # noqa: E402

OUT = REPO / "results/g3w3/w3o"
PROTOCOL = REPO / "docs/w3o_protocol.md"
PREDICTIONS = REPO / "results/g3w3/w3j/w3j_predictions.csv.gz"
SAVED = REPO / "results/g3w/followup"                 # G3-W2'nin 13 Aralık sonuçları
COPIES = ("original", "whatsapp", "instagram", "reshared")
SIZE_GROUPS = 10


def percent(values):
    return [100 * v for v in values]


def degradations(frozen, scorers):
    """A: 33 bozulmada sitenin üç cevabı ve temize göre fark; sekiz klasörün ortalaması."""
    rows = pd.read_csv(E.MAIN_FEATURES / "clean/test_official/rows.csv", usecols=["generator", "label", "path"])
    boot = StrataBootstrap((rows.label.astype(str) + "|" + rows.generator).to_numpy())
    views = ["clean", *sorted(p.parent.name for p in E.MAIN_FEATURES.glob("g6_*/test_official"))]
    assert len(views) == 34
    records, clean = [], {}
    for view in views:
        paths = pd.read_csv(E.MAIN_FEATURES / view / "test_official/rows.csv", usecols=["path"]).path
        assert paths.equals(rows.path), f"{view}: satır sırası temizle aynı değil"
        X = E.MainFeatures(f"{view}/test_official")
        for model, scorer in scorers.items():
            s = score_all(scorer, X)
            hits = decisions(s, frozen[model])
            clean.setdefault(model, hits)
            means, auc = boot.means(np.c_[hits, hits - clean[model]]), 100 * mean_auc(s, rows)
            for y in (0, 1):
                point, draws = label_mean(means, y)
                low, high = interval(draws)
                values = dict(zip(MEASURES, percent(point)), site_ai_low=100 * low[0], site_ai_high=100 * high[0],
                              change=100 * point[4], change_low=100 * low[4], change_high=100 * high[4])
                records.append(dict(view=view, y=y, detector=model, auc=auc, **values))
        print("   A", view, flush=True)
    return pd.DataFrame(records)


def grouped_auc(y, s, groups):
    """Her boyut grubunun içindeki AUC'lerin, gerçek × YZ çift sayısıyla ağırlıklı ortalaması."""
    parts = []
    for g in np.unique(groups):
        ai, real = s[(groups == g) & (y == 1)], s[(groups == g) & (y == 0)]
        if len(ai) and len(real):
            parts.append((E.placements(ai, real)[0].mean(), len(ai) * len(real)))
    return np.average([p[0] for p in parts], weights=[p[1] for p in parts])


def size_control(table, models):
    """B: WildAIGC'de boyutu yakın görüntüler arasında ayırma gücü."""
    part = table[table.exam_set.eq("S5")].reset_index(drop=True)
    sizes = pd.read_csv(REPO / "configs/splits/g7c_wildaigc.csv")
    assert part.y.equals(sizes.label), "WildAIGC satır sırası farklı"
    y, rng = part.y.to_numpy(), np.random.default_rng(SEED)
    real, ai = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    draws = [np.r_[real[rng.integers(0, len(real), len(real))], ai[rng.integers(0, len(ai), len(ai))]] for _ in range(B)]
    sides, records = sizes[["width", "height"]], []
    for name, side in (("short", sides.min(axis=1)), ("long", sides.max(axis=1))):
        groups, side = pd.qcut(side, SIZE_GROUPS, labels=False, duplicates="drop").to_numpy(), side.to_numpy()
        size_auc = E.placements(-side[ai].astype(float), -side[real].astype(float))[0].mean()
        for model in models:
            s = part[model].to_numpy()
            low, high = interval([grouped_auc(y[i], s[i], groups[i]) for i in draws])
            records.append(dict(side=name, detector=model, size_only_auc=100 * size_auc, overall_auc=100 * E.placements(s[ai], s[real])[0].mean(),
                                within_auc=100 * grouped_auc(y, s, groups), within_low=100 * low, within_high=100 * high,
                                spearman_real=spearmanr(s[real], side[real])[0], spearman_ai=spearmanr(s[ai], side[ai])[0]))
    return pd.DataFrame(records)


def copies(table, frozen, models):
    """C: Frontier'in dört kopyası ayrı; özgüne göre fark aynı görüntüler üzerinden."""
    part, records = table[table.exam_set.eq("S9")], []
    for y in (0, 1):
        rows = part[part.y.eq(y)]
        images = np.sort(rows.cluster.unique())
        draws = np.random.default_rng(SEED).integers(0, len(images), (B, len(images)))
        for model in models:
            hits = {}
            for copy in COPIES:
                one = rows[rows.variant.eq(copy)].set_index("cluster")[model]
                assert one.index.is_unique
                values = np.full((len(images), len(MEASURES)), np.nan)
                values[np.searchsorted(images, one.index)] = decisions(one.to_numpy(), frozen[model])
                hits[copy] = values
                change = values[:, 0] - hits["original"][:, 0]
                low, high = interval(np.nanmean(values[draws, 0], 1))
                change_low, change_high = interval(np.nanmean(change[draws], 1))
                records.append(dict(copy=copy, y=y, detector=model, n=len(one), **dict(zip(MEASURES, percent(np.nanmean(values, 0)))),
                                    site_ai_low=100 * low, site_ai_high=100 * high,
                                    change=100 * np.nanmean(change), change_low=100 * change_low, change_high=100 * change_high))
    return pd.DataFrame(records)


def scale_matching(table, scorers):
    """D: COCOAI'de YZ görüntüleri gerçeklerin ölçeğine getirilince AUC ne kadar değişiyor?"""
    part = table[table.exam_set.eq("S7")].reset_index(drop=True)
    rows = pd.read_csv(E.MAIN_FEATURES / "clean/cocoai_test/rows.csv", usecols=["generator", "label", "stem"])
    assert part.y.equals(rows.label)
    scaled = pd.read_csv(E.MAIN_FEATURES / "clean/cocoai_test_scaled/rows.csv", usecols=["generator", "stem"])
    X, records = E.MainFeatures("clean/cocoai_test_scaled"), []
    for model, scorer in scorers.items():
        s, real = score_all(scorer, X), part[model][part.y.eq(0)].to_numpy()
        for generator in sorted(scaled.generator.unique()):
            before = rows[rows.generator.eq(generator) & rows.label.eq(1)].sort_values("stem")
            after = scaled[scaled.generator.eq(generator)].sort_values("stem")
            assert np.array_equal(before.stem, after.stem)
            a, b = E.placements(part[model].to_numpy()[before.index], real), E.placements(s[after.index], real)
            change = b[0].mean() - a[0].mean()
            error = np.sqrt((b[0] - a[0]).var(ddof=1) / len(before) + (b[1] - a[1]).var(ddof=1) / len(real))
            records.append(dict(generator=generator, detector=model, auc=100 * a[0].mean(), auc_scaled=100 * b[0].mean(),
                                change=100 * change, change_low=100 * (change - 1.96 * error), change_high=100 * (change + 1.96 * error)))
    return pd.DataFrame(records)


def validation_rest(scorers):
    """GenImage doğrulama verisinin seçime girmeyen kısmı (§8.27)."""
    chosen = set(pd.read_csv(E.SPLITS / "v2_val_sel.csv", usecols=["path"]).path)
    parts = []
    for folder in ("clean/val_v2", "clean/val_sd14"):
        rows = pd.read_csv(E.MAIN_FEATURES / folder / "rows.csv", usecols=["label", "path"])
        X = E.MainFeatures(folder)
        parts.append(pd.DataFrame(dict(y=rows.label, **{m: score_all(scorer, X) for m, scorer in scorers.items()}))[~rows.path.isin(chosen)])
    result = pd.concat(parts, ignore_index=True)
    assert len(result) == 183_862
    return result


def calibration(table, frozen, scorers):
    """E: Sitenin gösterdiği olasılık ne kadar tutuyor?"""
    sets = {("val_rest", "all"): validation_rest(scorers), ("S3_openfake", "all"): table[table.exam_set.eq("S3")],
            ("S4_fodb", "all"): table[table.exam_set.eq("S4")], ("S5_wildaigc", "all"): table[table.exam_set.eq("S5")]}
    sets |= {("S9_frontier", c): table[table.exam_set.eq("S9") & table.variant.eq(c)] for c in COPIES}
    coco = table[table.exam_set.eq("S7")]
    sets["S7_cocoai", "all"] = coco
    sets |= {("S7_cocoai", g): coco[coco.y.eq(0) | coco.model.eq(g)] for g in sorted(coco.model[coco.y.eq(1)].unique())}
    records = []
    for (name, group), part in sets.items():
        y, rng = part.y.to_numpy(), np.random.default_rng(SEED)
        real, ai = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        draws = [np.r_[real[rng.integers(0, len(real), len(real))], ai[rng.integers(0, len(ai), len(ai))] if len(ai) else ai] for _ in range(B)]
        for model in scorers:
            fit = frozen[model]["probability"]
            p = 1 / (1 + np.exp(-(fit["slope"] * part[model].to_numpy() + fit["intercept"])))
            point = calibration_metrics(p, y)
            record = dict(set=name, group=group, detector=model, n_real=len(real), n_ai=len(ai), **{k: 100 * v for k, v in point.items()})
            key = "ece" if "ece" in point else "mean_p_real"
            low, high = interval([calibration_metrics(p[i], y[i])[key] for i in draws])
            records.append(record | dict(main_measure=key, low=100 * low, high=100 * high))
        print("   E", name, group, flush=True)
    return pd.DataFrame(records)


def check_previous(results):
    """G3-W2'nin yeni sayıları eski kayıtlarla aynı mı? Her ölçümün en büyük farkı (puan)."""
    old_rates = pd.read_csv(SAVED / "g6_t1.csv").assign(y=lambda d: d.label.eq("ai").astype(int)).set_index(["view", "y"])
    old_scale = pd.read_csv(SAVED / "g5b.csv").set_index("generator")
    old_fit = pd.read_csv(SAVED / "calibration.csv").query("model == 'g3w2'").set_index(["set", "group"])
    exam = pd.read_csv(REPO / "results/g3w/exam_results.csv").query("set == 'S9'").set_index("group")
    new = {name: frame[frame.detector.eq("g3w2")] for name, frame in results.items()}
    rates, scale = new["degradations"].set_index(["view", "y"]), new["scale"].set_index("generator")
    fit, shared = new["calibration"].set_index(["set", "group"]), new["copies"]
    labels = shared["copy"] + shared.y.map({0: " gerçek", 1: " YZ"})
    gaps = dict(degradations=max((rates[a] - 100 * old_rates.loc[rates.index, b]).abs().max() for a, b in (
                    ("site_ai", "g3w2_ai"), ("site_unsure", "g3w2_unsure"), ("auc", "auc_g3w2"))),
                scale=(scale.change - 100 * old_scale.d_g3w2).abs().max(),
                calibration=max((fit[k] - 100 * old_fit.loc[fit.index, k]).abs().max() for k in ("ece", "mean_p_real")),
                copies=np.abs(shared.site_ai.to_numpy() - exam.loc[labels, "g3w2_ai"].to_numpy()).max())
    print("G3-W2 kayıttan en büyük fark (puan):", {k: round(float(v), 4) for k, v in gaps.items()})
    if not max(gaps.values()) < .02:
        raise SystemExit("G3-W2 kayıtlı sonucu üretmiyor; ölçüm durduruldu.")
    return {k: float(v) for k, v in gaps.items()}


def read_expectations(results):
    """docs/w3o_protocol.md: B'nin okuma kuralı ve dokuz beklenti."""
    rates = results["degradations"].query("view != 'clean'").pivot(index=["y", "view"], columns="detector", values="site_ai")
    new = {name: frame[frame.detector.eq("g3w3")] for name, frame in results.items()}
    shared, fit = new["copies"], new["calibration"].set_index(["set", "group"])
    coco = fit.loc["S7_cocoai"].drop("all").ece
    beyond_size = bool(new["size"].within_low.min() >= 70)
    met = {1: rates.loc[0].g3w3.mean() < rates.loc[0].g3w2.mean(),
           2: rates.loc[0].g3w3.idxmax() == "g6_blur5" and 10 <= rates.loc[0].g3w3.max() <= 25,
           3: rates.loc[1].g3w3["g6_noise0p01"] < 70, 4: beyond_size,
           5: shared[shared.y.eq(1)].change.abs().max() <= 5, 6: shared[shared.y.eq(0)].site_ai.max() <= 5,
           7: new["scale"].change.abs().max() <= .5, 8: fit.mean_p_real["S4_fodb", "all"] <= 5,
           9: coco.idxmax() == "midjourney_v6" and coco.max() > 10.8}
    return dict(information_beyond_size=beyond_size, expectations_met={str(k): bool(v) for k, v in met.items()})


def main():
    only_check = sys.argv[1:] == ["check"]
    if (OUT / "w3o_run.json").exists():
        raise SystemExit("Bu ölçüm zaten yapılmış; sonuçlar results/g3w3/w3o içinde.")
    models = ["g3w2"] if only_check else list(MODEL_FILES)
    run = dict(protocol_sha256=file_hash(PROTOCOL), started=datetime.now().isoformat(timespec="seconds"))
    frozen, scorers = load_models(models)
    table = pd.read_csv(PREDICTIONS, low_memory=False, usecols=["exam_set", "y", "model", "variant", "cluster", *models])
    results = dict(size=size_control(table, models), copies=copies(table, frozen, models), scale=scale_matching(table, scorers),
                   calibration=calibration(table, frozen, scorers), degradations=degradations(frozen, scorers))
    run["largest_gap_to_previous_g3w2"] = check_previous(results)
    if only_check:
        print("Denetim tamam. G3-W3 ölçülmedi, dosya yazılmadı.")
        return
    run["reading"] = read_expectations(results)
    OUT.mkdir(exist_ok=True)
    for name, frame in results.items():
        frame.to_csv(OUT / f"w3o_{name}.csv", index=False)
    (OUT / "w3o_run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    print(json.dumps(run, indent=1))


if __name__ == "__main__":
    main()
