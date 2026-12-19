"""S2'yi sitenin kendi koduyla (Analyzer ve dosya etiketi) geçirir; kararların W3-J sınavıyla aynı çıktığını denetler.

Seçim yapmaz, yalnız siteye geçişi doğrular. Dosya adı ve görüntü yazılmaz, yalnız toplamlar kaydedilir.

    realis/.venv/Scripts/python.exe experiments/g3w3/w3k_s2_site.py
"""
import csv
import gzip
import io
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import c2pa  # noqa: E402, F401  Eksik okuyucu sessizce atlanmasın.

from experiments.g3w.paths import DATA  # noqa: E402
from experiments.g3w.s2_exam import LISTS, primary_view, verified  # noqa: E402
from realis.photo import read_photo  # noqa: E402
from src.app.analyze import Analyzer  # noqa: E402
from src.explain.card import decide, load_thresholds, with_provenance  # noqa: E402
from src.explain.provenance import read_provenance  # noqa: E402

DECISIONS = ("real", "unsure", "ai")
OUT = REPO / "results/g3w3/w3k"


def main():
    root, analyzer = DATA / "Sinav Seti", Analyzer("cuda")
    table = verified(root, "S2.csv", LISTS["S2.csv"]).decode("utf-8-sig")
    with gzip.open(REPO / "results/g3w3/w3j/w3j_predictions.csv.gz", "rt", encoding="utf-8") as stream:
        exam_scores = [float(row["g3w3"]) for row in csv.DictReader(stream) if row["exam_set"] == "S2"]

    limits, changed = load_thresholds(), 0
    main_view, original, final, differences = [], [], [], []
    rows = list(csv.DictReader(io.StringIO(table), delimiter=";"))
    for row, expected in zip(rows, exam_scores, strict=True):
        data = verified(root, row["dosya"], row["sha256"])
        photo = read_photo(data)
        card = analyzer(photo.img, photo.file_format)["card"]
        view = primary_view(photo.img, row["grup"])
        main_card = card if view is photo.img else analyzer(view)["card"]
        is_ai = row["grup"] == "YZ"
        main_view.append((is_ai, main_card["decision"]))
        original.append((is_ai, card["decision"]))
        final.append((is_ai, with_provenance(card, read_provenance(data, photo.file_format))["decision"]))
        changed += main_card["decision"] != decide(expected, limits)[0]
        differences.append(abs(main_card["score"] - expected))
    if max(differences) > .01 or changed:
        raise ValueError(f"Site sınavdan farklı: en büyük skor farkı {max(differences)}, değişen karar {changed}")

    def counts(decisions, is_ai):
        return [sum(pair == (is_ai, d) for pair in decisions) for d in DECISIONS]

    result = dict(model=card["model"], images=len(rows), largest_score_difference=round(max(differences), 4), changed_decisions=changed,
                  ai_counts=counts(main_view, True), real_counts=counts(main_view, False),
                  original_hits=counts(original, True)[2], with_record=counts(final, True)[2],
                  real_final_counts=counts(final, False))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "s2_site.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
