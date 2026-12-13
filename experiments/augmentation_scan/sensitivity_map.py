"""Duyarlılık haritası (§8.34 A): dondurulmuş G3, 72 koşulda. Test anında artırma (D) da raporlanır."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from experiments.augmentation_scan.common import RESULTS, ROOT, load  # noqa: E402
from src.features.transforms import CONDITIONS  # noqa: E402

AI_THRESHOLD = .44449
# küme → (izin verilen en çok yanlış alarm artışı, yakalama düşüşü, AUC düşüşü)
LIMITS = {"genimage_dev": (3, -5, -1), "openfake_dev": (3, -5, -2)}
TTA = {"+ayna": ["clean", "flip"], "4 yön": ["clean", "rot90", "rot180", "rot270"],
       "3 kırpma": ["clean", "corner_top_left", "corner_bottom_right"],
       "temiz + kırpma + ayna": ["clean", "crop75", "flip"]}


def g3_scores(name):
    p = np.load(ROOT / "results" / "g2_g3" / "params_g3.npz")
    w, b = p["w"].astype(np.float64), float(p["b"])
    X, names, rows = load(name, "conditions")
    return np.stack([X[:, j].astype(np.float32) @ w + b for j in range(len(names))], 1), names, rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    table = {name: {"group": CONDITIONS[name].group} for name in CONDITIONS}
    for data, (max_fa, min_catch, min_auc) in LIMITS.items():
        s, names, rows = g3_scores(data)
        y, flagged = rows.label.values, s >= AI_THRESHOLD
        real, ai = y == 0, y == 1
        for j, name in enumerate(names):
            table[name] |= {
                f"{data}_fa": 100 * flagged[real, j].mean(), f"{data}_catch": 100 * flagged[ai, j].mean(),
                f"{data}_auc": 100 * roc_auc_score(y, s[:, j]),
                f"{data}_shift_real": (s[real, j] - s[real, 0]).mean(),
                f"{data}_shift_ai": (s[ai, j] - s[ai, 0]).mean(),
                f"{data}_changed": 100 * (flagged[:, j] != flagged[:, 0]).mean()}
        clean = table["clean"]
        for name in names:
            r = table[name]
            diff = {k: r[f"{data}_{k}"] - clean[f"{data}_{k}"] for k in ("fa", "catch", "auc")}
            r |= {f"{data}_d_{k}": v for k, v in diff.items()}
            r[f"{data}_problem"] = diff["fa"] >= max_fa or diff["catch"] <= min_catch or diff["auc"] <= min_auc
        for name, views in TTA.items():
            q = s[:, [names.index(v) for v in views]].mean(1)
            print(f"{data} {name:22s} yanlış alarm {100 * (q[real] >= AI_THRESHOLD).mean():5.1f} "
                  f"yakalama {100 * (q[ai] >= AI_THRESHOLD).mean():5.1f} AUC {100 * roc_auc_score(y, q):.2f}")
    out = pd.DataFrame(table).T
    out.to_csv(RESULTS / "sensitivity_map.csv", index_label="condition")
    with pd.option_context("display.width", 260, "display.max_rows", 100, "display.max_columns", 40):
        print(out.map(lambda v: round(v, 1) if isinstance(v, float) else v).to_string())


if __name__ == "__main__":
    main()
