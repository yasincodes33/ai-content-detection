"""W3-J'nin kayıtlı skorlarından ek tablolar: küme başına fark ve aralık, kalibrasyon. Model çalıştırmaz.

    python experiments/g3w3/w3j_report.py
Çıktı: results/g3w3/w3j/w3j_changes.csv, w3j_calibration.csv
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from w3j_exam import FROZEN, MODEL_FILES, OUT, paired_change  # noqa: E402

PAIRS = {"qwen": ("qwen_clean_ai", "qwen_clean_real"), "openfake": ("openfake_still", "docci"), "wildaigc": ("wildaigc_ai", "wildaigc_real"),
         "genimage": ("genimage_ai", "genimage_real"), "cocoai": ("cocoai_ai", "coco"), "frontier": ("frontier_ai", "frontier_real")}
BINS = 10


def changes(table, frozen):
    """Ortak eşikte ve sitenin 'YZ' / 'gerçek' cevaplarında G3-W3 − G3-W2 farkı."""
    limits = {"comparison": lambda m: (table[m], frozen[m]["comparison_threshold"]),
              "site_ai": lambda m: (table[m], frozen[m]["upper"]),
              "site_real": lambda m: (-table[m], -frozen[m]["lower"])}
    records = []
    for decision, limit in limits.items():
        data, thresholds = table.copy(), {}
        for model in MODEL_FILES:
            data[model], value = limit(model)
            thresholds[model] = dict(comparison_threshold=value)
        for group in table.group.unique():
            records.append(dict(decision=decision, group=group, y=int(table.y[table.group.eq(group)].iloc[0]),
                                **paired_change(data, thresholds, [group])))
    return pd.DataFrame(records)


def calibration(table, frozen):
    """Dondurulan Platt olasılığıyla ECE ve Brier; gerçek ve YZ'ye eşit ağırlık."""
    records = []
    for pair, groups in PAIRS.items():
        rows = table[table.group.isin(groups)]
        y = rows.y.to_numpy()
        weight = np.where(y == 1, .5 / (y == 1).sum(), .5 / (y == 0).sum())
        for model in MODEL_FILES:
            fit = frozen[model]["probability"]
            p = 1 / (1 + np.exp(-(fit["slope"] * rows[model].to_numpy() + fit["intercept"])))
            bins = np.minimum((p * BINS).astype(int), BINS - 1)
            gaps = np.bincount(bins, weight * (p - y), BINS)
            records.append(dict(pair=pair, detector=model, ece=100 * np.abs(gaps).sum(), brier=(weight * (p - y) ** 2).sum(),
                                ai_below_20=100 * (p[y == 1] < .2).mean(), real_above_80=100 * (p[y == 0] > .8).mean()))
    return pd.DataFrame(records)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))["models"]
    table = pd.read_csv(OUT / "w3j_predictions.csv.gz", low_memory=False)
    for name, frame in (("changes", changes(table, frozen)), ("calibration", calibration(table, frozen))):
        frame.to_csv(OUT / f"w3j_{name}.csv", index=False)
        print(f"\n{name}\n{frame.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()
