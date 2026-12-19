"""Jürinin iki testi G3-W3 ile: T1 (parça karıştırma) ve T2 (renk eşitleme). Protokol: docs/w3m_protocol.md.

Yalnız kayıtlı özellikler okunur; model ve sınırlar değişmez. G3-W2 aynı koşuda denetim olarak yeniden ölçülür.

    python experiments/g3w3/w3m_jury_tests.py
Çıktı: results/g3w3/w3m/ (w3m_t1.csv, w3m_t2.csv, w3m_t2_differences.csv, w3m_run.json)
"""
import json
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/g3w3")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.g3w import common as E  # noqa: E402
from experiments.g3w.followup_g5_g6_g7 import B, SEED, StrataBootstrap, interval, label_mean, mean_auc  # noqa: E402
from w3j_exam import MODEL_FILES, file_hash, load_models, score_all  # noqa: E402

OUT = REPO / "results/g3w3/w3m"
PROTOCOL = REPO / "docs/w3m_protocol.md"
SAVED = REPO / "results/g3w/followup"                 # G3-W2'nin 13 Aralık sonuçları
T1_VIEWS = ("clean", "t1_id", "t1_ps128", "t1_ps64", "t1_ps32", "t1_ps16")
T2_DIFFERENCES = (("F_kanal", "F"), ("F_b16", "R_b16F"), ("R_kanalF", "R"), ("R_b16F", "R"))
MEASURES = ("site_ai", "site_unsure", "site_real", "common_ai")


def decisions(s, limits):
    """Skorlar → sitenin üç cevabı ve ortak eşikteki "yapay zekâ" kararı (0 / 1 sütunları)."""
    ai, real = s >= limits["upper"], s <= limits["lower"]
    return np.c_[ai, ~ai & ~real, real, s >= limits["comparison_threshold"]].astype(np.float32)


def t1(frozen, scorers):
    rows = pd.read_csv(E.MAIN_FEATURES / "clean/test_official/rows.csv", usecols=["generator", "label", "path"])
    boot = StrataBootstrap((rows.label.astype(str) + "|" + rows.generator).to_numpy())
    records, clean = [], {}
    for view in T1_VIEWS:
        folder = f"{view}/test_official"
        paths = pd.read_csv(E.MAIN_FEATURES / folder / "rows.csv", usecols=["path"]).path
        assert paths.equals(rows.path), f"{view}: satır sırası temizle aynı değil"
        X = E.MainFeatures(folder)
        for name, scorer in scorers.items():
            s = score_all(scorer, X)
            if view == "clean":
                clean[name] = s
            elif view == "t1_id":
                assert np.abs(s - clean[name]).max() < 1e-3, "Boş karıştırma temizden farklı"
            means, auc = boot.means(decisions(s, frozen[name])), 100 * mean_auc(s, rows)
            for y in (0, 1):
                point, draws = label_mean(means, y)
                low, high = interval(draws)
                records.append(dict(view=view, detector=name, y=y, auc=auc) | {
                    key: value for j, m in enumerate(MEASURES)
                    for key, value in ((m, 100 * point[j]), (f"{m}_low", 100 * low[j]), (f"{m}_high", 100 * high[j]))})
        print("   T1", view, flush=True)
    return pd.DataFrame(records)


def t2(frozen, scorers):
    rows = pd.read_csv(E.MAIN_FEATURES / "clean/t2/rows.csv", usecols=["generator", "cls", "stem"])
    rows["pair"] = rows.generator + "/" + rows.stem
    index = {view: part.sort_values("pair").index.to_numpy() for view, part in rows.groupby("cls", sort=False)}
    pairs = rows.pair.to_numpy()[index["R"]]
    assert all((rows.pair.to_numpy()[i] == pairs).all() for i in index.values()), "Görünümler aynı çiftleri içermiyor"
    rng, folders = np.random.default_rng(SEED), rows.generator.to_numpy()[index["R"]]
    draws = np.concatenate([p[rng.integers(0, len(p), (B, len(p)))] for p in (np.flatnonzero(folders == f) for f in sorted(set(folders)))], 1)
    X, records, differences = E.MainFeatures("clean/t2"), [], []
    for name, scorer in scorers.items():
        s, rates, points = score_all(scorer, X), {}, {}
        reference = s[index["R"]]
        for view, i in index.items():
            hits = decisions(s[i], frozen[name])
            rates[view], points[view] = hits[draws, 0].mean(1), hits.mean(0)
            auc = interval(np.array([E.placements(s[i][d], reference[d])[0].mean() for d in draws]))
            low, high = interval(rates[view])
            records.append(dict(view=view, detector=name, **dict(zip(MEASURES, 100 * points[view])), site_ai_low=100 * low, site_ai_high=100 * high,
                                auc=100 * E.placements(s[i], reference)[0].mean(), auc_low=100 * auc[0], auc_high=100 * auc[1]))
        for a, b in T2_DIFFERENCES:
            low, high = interval(rates[a] - rates[b])
            differences.append(dict(comparison=f"{a} - {b}", detector=name, change=100 * (points[a][0] - points[b][0]), low=100 * low, high=100 * high))
        print("   T2", name, flush=True)
    return pd.DataFrame(records), pd.DataFrame(differences)


def check_previous(first, second):
    """G3-W2'nin site cevapları 13 Aralık kaydıyla aynı mı? En büyük fark (puan)."""
    old1 = pd.read_csv(SAVED / "g6_t1.csv").assign(y=lambda d: d.label.eq("ai").astype(int)).set_index(["view", "y"]).g3w2_ai
    new1 = first[first.detector.eq("g3w2")].set_index(["view", "y"]).site_ai
    old2 = pd.read_csv(SAVED / "t2.csv").query("model == 'g3w2'").set_index("view").ai
    new2 = second[second.detector.eq("g3w2")].set_index("view").site_ai
    gap = max((new1 - 100 * old1.loc[new1.index]).abs().max(), (new2 - 100 * old2.loc[new2.index]).abs().max())
    assert gap < .02, f"G3-W2 kayıtlı sonuçtan farklı ({gap:.3f} puan)"
    return float(gap)


def read_rules(first, second, differences, name):
    """docs/w3m_protocol.md: T2 okuma kuralları ve beklentiler."""
    d = differences[differences.detector.eq(name)].set_index("comparison")
    t = second[second.detector.eq(name)].set_index("view")
    v = first[first.detector.eq(name)].set_index(["view", "y"]).site_ai
    rules = {"1_informative": t.loc["F", "auc_low"] >= 80,
             "2_tone_not_decisive": d.low["F_kanal - F"] >= -5 and d.high["F_kanal - F"] <= 5,
             "3_layout_over_colour": d.low["F_b16 - R_b16F"] > 0,
             "4_operation_harmless": d.high[["R_kanalF - R", "R_b16F - R"]].max() <= 5}
    expected = {"1": v["t1_ps128", 0] <= 2 and v["clean", 1] - v["t1_ps128", 1] <= 4, "2": v["t1_ps16", 0] >= 50,
                "3": rules["2_tone_not_decisive"], "4": rules["3_layout_over_colour"] and rules["4_operation_harmless"]}
    return dict(rules={k: bool(x) for k, x in rules.items()}, expectations_met={k: bool(x) for k, x in expected.items()})


def main():
    if (OUT / "w3m_run.json").exists():
        raise SystemExit("Bu ölçüm zaten yapılmış; sonuçlar results/g3w3/w3m içinde.")
    run = dict(protocol_sha256=file_hash(PROTOCOL), started=datetime.now().isoformat(timespec="seconds"))
    frozen, scorers = load_models(MODEL_FILES)
    first = t1(frozen, scorers)
    second, differences = t2(frozen, scorers)
    run["largest_gap_to_previous_g3w2"] = check_previous(first, second)
    run["reading"] = {name: read_rules(first, second, differences, name) for name in MODEL_FILES}
    OUT.mkdir(exist_ok=True)
    for name, table in (("t1", first), ("t2", second), ("t2_differences", differences)):
        table.to_csv(OUT / f"w3m_{name}.csv", index=False)
    (OUT / "w3m_run.json").write_text(json.dumps(run, indent=1), encoding="utf-8")
    print(json.dumps(run, indent=1))


if __name__ == "__main__":
    main()
