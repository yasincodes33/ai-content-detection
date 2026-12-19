"""G3-W3'ü siteye taşır: bölge dosyası, puan dağılımı ve "Ne kadar doğru?" sayfasının sayıları.

Hiçbir değer yeniden seçilmez; hepsi W3-I'da dondurulan eşiklerden ve W3-J sınavının kayıtlı skorlarından gelir.

    python experiments/g3w3/w3k_site_files.py zones
    realis/.venv/Scripts/python.exe experiments/g3w3/w3k_s2_site.py      # S2'yi sitenin kendi yoluyla denetler
    python experiments/g3w3/w3k_site_files.py accuracy
"""
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/g3w3")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from experiments.g3w import site_distribution as D  # noqa: E402
from src.explain.card import density  # noqa: E402
from src.models.mlp import load_ensemble  # noqa: E402

FOLDER, EXAM = REPO / "results/g3w3/w3i", REPO / "results/g3w3/w3j"
PARAMS, ZONES = FOLDER / "params_g3w3.npz", FOLDER / "zones_g3w3.json"
DISTRIBUTION = REPO / "results/card/score_distribution_g3w3.json"
ACCURACY = REPO / "realis/page/accuracy.json"
SITE_S2 = REPO / "results/g3w3/w3k/s2_site.json"
STABLE_DIFFUSION = ("sd21", "sdxl", "sd3")


def write_json(path, data, **options):
    path.write_text(json.dumps(data, ensure_ascii=False, **options) + "\n", encoding="utf-8", newline="\n")


def zones():
    frozen = json.loads((FOLDER / "w3i_frozen.json").read_text(encoding="utf-8"))
    model = frozen["models"]["g3w3"]
    if hashlib.sha256(PARAMS.read_bytes()).hexdigest() != model["sha256"]:
        raise ValueError("G3-W3 dondurulduktan sonra değişmiş.")
    write_json(ZONES, dict(
        model=PARAMS.name, sha256=model["sha256"], lower=model["lower"], upper=model["upper"],
        rule="s >= upper: yapay zekâ; s <= lower: gerçek; arası kararsız", probability=model["probability"],
        source="Reddit geliştirme: üst sınır gerçeklerin %97, alt sınır durağan YZ'nin %3 yüzdeliği (w3i_frozen.json)",
        date=frozen["date"]), indent=1)

    score = load_ensemble(PARAMS)
    (reddit, r), (openfake, o), (fodb, _) = (D.scores(score, *part) for part in (
        ("reddit_dev", "raw"), ("openfake_dev", "raw"), ("fodb_dev", "upright")))
    real = np.r_[reddit[(r.source == "reddit_real").values], openfake[(o.y == 0).values], fodb]
    ai = np.r_[reddit[(r.source == "reddit_still").values], openfake[(o.y == 1).values]]
    write_json(DISTRIBUTION, dict(
        description="G3-W3 skor yoğunlukları (geliştirme verisi): gerçek = Reddit + OpenFake + FODB telefon; "
                    "yapay zekâ = Reddit durağan + OpenFake",
        n=dict(real=len(real), ai=len(ai)), x=D.GRID.tolist(),
        real=density(real, D.GRID, D.BANDWIDTH).round(6).tolist(), ai=density(ai, D.GRID, D.BANDWIDTH).round(6).tolist()))
    print(ZONES.read_text(encoding="utf-8"))


def accuracy():
    table = pd.read_csv(EXAM / "w3j_predictions.csv.gz", low_memory=False)
    limits, site = json.loads(ZONES.read_text(encoding="utf-8")), json.loads(SITE_S2.read_text(encoding="utf-8"))

    def counts(rows):
        s = rows.g3w3
        real, ai = int((s <= limits["lower"]).sum()), int((s >= limits["upper"]).sum())
        return [real, len(s) - real - ai, ai]

    def row(source, group, **filters):
        rows = table[table.group.eq(group)]
        for column, values in filters.items():
            rows = rows[rows[column].isin(values)]
        return [len(rows), source, [round(100 * n / len(rows), 1) for n in counts(rows)]]

    s2 = table[table.exam_set.eq("S2")]
    ai_counts, real_counts = counts(s2[s2.y.eq(1)]), counts(s2[s2.y.eq(0)])
    if [ai_counts, real_counts] != [site["ai_counts"], site["real_counts"]]:
        raise ValueError("S2 kararları sınavla site arasında farklı.")
    write_json(ACCURACY, dict(
        model="G3-W3", exam_date="2026-12-19", source="results/g3w3/w3j/w3j_predictions.csv.gz",
        # Satır sırası text.json'daki accuracy[5] ve accuracy[6] adlarıyla aynı olmalı.
        real=[row("GenImage", "genimage_real"), row("FODB", "fodb"), row("OpenFake (DOCCI)", "docci"),
              row("WildAIGC-Bench", "wildaigc_real")],
        generated=[row("GenImage", "genimage_ai"), row("Qwen-Image-Bench", "qwen_clean_ai"),
                   row("MS COCOAI", "cocoai_ai", model=STABLE_DIFFUSION), row("MS COCOAI", "cocoai_ai", model=["dalle3"]),
                   row("MS COCOAI", "cocoai_ai", model=["midjourney_v6"]), row("OpenFake", "openfake_still"),
                   row("frontier-image-video-bench", "frontier_ai", variant=["original"]), row("WildAIGC-Bench", "wildaigc_ai")],
        s2=dict(date="2026-12-19", source="results/g3w3/w3k/s2_site.json", ai_total=sum(ai_counts), real_total=sum(real_counts),
                hits=ai_counts[2], false_alarms=real_counts[2], original_hits=site["original_hits"], with_record=site["with_record"],
                auc=roc_auc_score(s2.y, s2.g3w3), ai_counts=ai_counts, real_counts=real_counts)), indent=2)
    print(ACCURACY.read_text(encoding="utf-8"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"zones": zones, "accuracy": accuracy}[sys.argv[1]]()
