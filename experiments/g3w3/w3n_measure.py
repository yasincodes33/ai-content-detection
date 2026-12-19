"""Yeni T2'nin ölçümü: yeniden üretilmiş fotoğraflarda renk eşitleme. Protokol: docs/w3n_protocol.md.

    python experiments/g3w3/w3n_measure.py views      # renk eşitlemeleri hazırlar, dedektör çalışmaz (işlemci)
    python experiments/g3w3/w3n_measure.py            # 300 fotoğrafı bir kez ölçer (ekran kartı)
Çıktı: results/g3w3/w3n/ (w3n_scores.csv.gz, w3n_rates.csv, w3n_differences.csv, w3n_run.json)
"""
import json
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/g3w3")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from src.features import transforms as T  # noqa: E402
from src.features.color_match import block_assign, closeness, exact_hist, same_channels, same_colors  # noqa: E402
from src.features.preprocess import read_rgb  # noqa: E402
from w3n_generate import OUT as IMAGES, SAMPLE, STRENGTHS  # noqa: E402

OUT = REPO / "results/g3w3/w3n"
VIEWS_FILE = IMAGES / "views.npz"
PROTOCOL = REPO / "docs/w3n_protocol.md"
BLOCK, DRAWS, SEED, JOBS = 16, 1000, 0, 8
MAIN = "F50"
DIFFERENCES = ("tone", "block", "gray")               # üretim + işlem − üretim


def gray(picture):
    """Parlaklığı koruyan siyah beyaz, üç kanalda aynı."""
    luma = np.rint(picture @ np.array([.299, .587, .114])).astype(np.uint8)
    return np.repeat(luma[..., None], 3, axis=2)


def make_views(stem):
    """Bir fotoğrafın bütün görünümleri; renk eşitliği her görüntüde denetlenir."""
    real = np.asarray(T.rc256(read_rgb(IMAGES / "R" / f"{stem}.jpg")))
    views, distances = {"R": real, "R_gray": gray(real)}, {}
    for name in STRENGTHS:
        fake = np.asarray(T.rc256(read_rgb(IMAGES / name / f"{stem}.jpg")))
        views |= {name: fake, f"{name}_tone": exact_hist(fake, real), f"{name}_block": block_assign(fake, real, BLOCK), f"{name}_gray": gray(fake),
                  f"R_tone_{name}": exact_hist(real, fake), f"R_block_{name}": block_assign(real, fake, BLOCK)}
        assert same_channels(views[f"{name}_tone"], real) and same_channels(views[f"R_tone_{name}"], fake)
        assert same_colors(views[f"{name}_block"], real, BLOCK) and same_colors(views[f"R_block_{name}"], fake, BLOCK)
        distances |= {v: closeness(views[v], real)["mae"] for v in (name, f"{name}_tone", f"{name}_block")}
    return views, distances


def prepare(rows):
    """Görünümleri üretip tek dosyada saklar."""
    if VIEWS_FILE.exists():
        with np.load(VIEWS_FILE) as saved:
            if saved["stems"].tolist() == rows.stem.tolist():
                return {v: saved[v] for v in saved.files if v != "stems"}
    results = Parallel(JOBS, verbose=1)(delayed(make_views)(stem) for stem in rows.stem)
    views = {v: np.stack([r[0][v] for r in results]) for v in results[0][0]}
    np.savez_compressed(VIEWS_FILE, stems=rows.stem.to_numpy(str), **views)
    distances = pd.DataFrame([r[1] for r in results]).mean().rename("mean_absolute_difference")
    OUT.mkdir(exist_ok=True)
    distances.rename_axis("view").to_csv(OUT / "w3n_distances.csv")
    return views


def resampled_rows(folders):
    """Klasör tabakalı çekilişler: [tekrar, fotoğraf]."""
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(folders == f) for f in sorted(set(folders))]
    return np.concatenate([g[rng.integers(0, len(g), (DRAWS, len(g)))] for g in groups], axis=1)


def interval(values):
    return np.percentile(values, [2.5, 97.5])


def summarize(scores, frozen, folders):
    """Görünüm başına oranlar ve "üretim + işlem − üretim" farkları (puan)."""
    from sklearn.metrics import roc_auc_score
    from w3m_jury_tests import MEASURES, decisions
    draws, rates, differences = resampled_rows(folders), [], []
    for model in frozen:
        table = scores[scores.detector.eq(model)].set_index("view").drop(columns="detector").astype(float)
        hits = {v: decisions(table.loc[v].to_numpy(), frozen[model]) for v in table.index}
        for view, hit in hits.items():
            low, high = interval(hit[draws, 0].mean(1))
            base = table.loc["R_gray" if view.endswith("_gray") else "R"]
            auc = 100 * roc_auc_score(np.r_[np.zeros(len(base)), np.ones(len(base))], np.r_[base, table.loc[view]])
            rates.append(dict(view=view, detector=model, **dict(zip(MEASURES, 100 * hit.mean(0))), site_ai_low=100 * low, site_ai_high=100 * high, auc=auc))
        pairs = [(f"{s}_{kind}", s) for s in STRENGTHS for kind in DIFFERENCES] + [(f"R_{kind}_{s}", "R") for s in STRENGTHS for kind in ("tone", "block")]
        for view, start in [*pairs, ("R_gray", "R")]:
            change = hits[view][:, 0] - hits[start][:, 0]
            low, high = interval(change[draws].mean(1))
            differences.append(dict(view=view, start=start, detector=model, change=100 * change.mean(), low=100 * low, high=100 * high))
    return pd.DataFrame(rates), pd.DataFrame(differences)


def read_verdict(low, high):
    return "belirleyici değil" if low >= -5 and high <= 5 else "belirleyici" if high < -5 else "belirsiz"


def read_rules(rates, differences, model="g3w3"):
    """docs/w3n_protocol.md: okuma kuralları ve beklentiler."""
    ai = rates[rates.detector.eq(model)].set_index("view").site_ai
    d = differences[differences.detector.eq(model)].set_index("view")
    rules = {"1_informative": bool(ai[MAIN] >= 50), "2_tone": read_verdict(*d.loc[f"{MAIN}_tone", ["low", "high"]]),
             "3_color": read_verdict(*d.loc[f"{MAIN}_gray", ["low", "high"]]), "4_operation_harmless": bool(d.high[f"R_tone_{MAIN}"] <= 5)}
    met = {"1": ai["F0"] < ai["F30"] < ai["F50"] < ai["F70"] and ai["F100"] >= 90, "2": ai["F0"] < 30, "3": rules["2_tone"] == "belirleyici değil",
           "4": d.change[f"{MAIN}_block"] <= -10, "5": d.change[f"{MAIN}_gray"] >= -15}
    return dict(rules=rules, expectations_met={k: bool(v) for k, v in met.items()})


def main():
    rows = pd.read_csv(SAMPLE).query("not pilot").reset_index(drop=True)
    missing = [s for s in rows.stem if not all((IMAGES / v / f"{s}.jpg").exists() for v in ("R", *STRENGTHS))]
    if missing:
        raise SystemExit(f"Üretim bitmemiş: {len(missing)} fotoğraf eksik.")
    views = prepare(rows)
    if sys.argv[1:] == ["views"]:
        print(f"{len(views)} görünüm hazır, dedektör çalıştırılmadı.")
        return
    if (OUT / "w3n_run.json").exists():
        raise SystemExit("Bu ölçüm zaten yapılmış; sonuçlar results/g3w3/w3n içinde.")
    from w3j_exam import MODEL_FILES, extract, file_hash, load_models, score_all
    run = dict(protocol_sha256=file_hash(PROTOCOL), started=datetime.now().isoformat(timespec="seconds"), photos=len(rows))
    features = {v: extract(list(pictures)) for v, pictures in views.items()}
    frozen, scorers = load_models(MODEL_FILES)
    scores = pd.DataFrame([dict(view=v, detector=m, **dict(zip(rows.stem, score_all(scorer, X)))) for m, scorer in scorers.items()
                           for v, X in features.items()])
    rates, differences = summarize(scores, frozen, rows.generator.to_numpy())
    run["reading"] = read_rules(rates, differences)
    OUT.mkdir(exist_ok=True)
    scores.to_csv(OUT / "w3n_scores.csv.gz", index=False, float_format="%.5f")
    rates.to_csv(OUT / "w3n_rates.csv", index=False)
    differences.to_csv(OUT / "w3n_differences.csv", index=False)
    (OUT / "w3n_run.json").write_text(json.dumps(run, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(run, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
