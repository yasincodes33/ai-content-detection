"""Adayların özeti (§8.34): birleşik skor, taban çizgisine göre fark, veto ve kabul.

    python -I experiments/augmentation_scan/summarize.py baseline flip rot90 …
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.augmentation_scan.common import RESULTS, SUFFIX, Scan  # noqa: E402
from src.features.transforms import CONDITIONS  # noqa: E402

Z = 2.95                            # 16 aday için Bonferroni
GROUPS = ("geometry", "size", "crop", "overlay", "compression", "sharing", "sharpness", "color")


def main(candidates):
    sys.stdout.reconfigure(encoding="utf-8")
    scan = Scan.open()
    parts = {c: scan.components(c) for c in candidates}
    base, group = parts[candidates[0]], np.array([CONDITIONS[n].group for n in scan.names])
    rows = []
    for name, x in parts.items():
        diff, se = scan.difference(x, base)
        rows.append({
            "candidate": name, "score": 100 * x["score"], "diff": 100 * diff, "low": 100 * (diff - Z * se),
            "high": 100 * (diff + Z * se), "clean_genimage": 100 * x["auc1"][0], "clean_openfake": 100 * x["auc2"][0],
            "mean_genimage": 100 * x["auc1"].mean(), "mean_openfake": 100 * x["auc2"].mean(),
            "profile_fa": 100 * x["profile_fa"], "still_at_10": 100 * x["still"][0], "video_at_10": 100 * x["video"][0],
            **{f"openfake_{g}": 100 * x["auc2"][group == g].mean() for g in GROUPS}})
    out = pd.DataFrame(rows)
    first = out.iloc[0]
    out["veto"] = ((out.clean_genimage < first.clean_genimage - .3) | (out.clean_openfake < first.clean_openfake - .5)
                   | (out.profile_fa > first.profile_fa + 1))
    out["accepted"] = (out.low > 0) & ~out.veto
    out.to_csv(RESULTS / f"summary{SUFFIX}.csv", index=False)
    with pd.option_context("display.width", 260, "display.max_columns", 40):
        print(out.round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
