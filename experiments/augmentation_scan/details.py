"""Seçilen adayların koşul ayrıntısı ve test anında artırma (§8.34).

    python -I experiments/augmentation_scan/details.py baseline crop rot90
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from experiments.augmentation_scan.common import FOLDS, GENERATORS, Scan  # noqa: E402

SHOWN = ["clean", "flip", "rot90", "rot180", "tilt15", "tilt45", "tilt15_black", "crop50", "corner_bottom_right",
         "webp40", "jpeg30", "whatsapp", "screenshot", "caption", "watermark", "noise1", "noise5", "post_noise",
         "post_jpeg70", "blur2", "motion_blur", "smooth", "gray", "vignette"]
TTA = {"tek görünüm": ["clean"], "+ayna": ["clean", "flip"], "+kırpma75": ["clean", "crop75"],
       "+kırpma50": ["clean", "crop50"], "kırpma75 + 50": ["clean", "crop75", "crop50"],
       "3 kırpma": ["clean", "corner_top_left", "corner_bottom_right"],
       "4 yön": ["clean", "rot90", "rot180", "rot270"],
       "5 görünüm": ["clean", "flip", "crop75", "corner_top_left", "corner_bottom_right"]}


def main(candidates):
    sys.stdout.reconfigure(encoding="utf-8")
    scan = Scan.open()
    n_still, n_video = (((scan.y2 == 1) & (scan.kind == k)).sum() for k in ("image", "video"))
    print("OpenFake: yanlış alarm / yakalama (eşik temizde %10)  ||  GenImage: yanlış alarm / yakalama (temizde %5)")
    table = {}
    for name in candidates:
        x = scan.components(name)
        catch2 = (x["still"] * n_still + x["video"] * n_video) / (n_still + n_video)
        for cond in SHOWN + [f"ORTALAMA ({len(scan.names)})"]:
            j = scan.names.index(cond) if cond in scan.names else slice(None)
            fa2, c2, fa1, c1 = (100 * np.mean(v[j]) for v in (x["fa2"], catch2, x["fa1"], x["catch1"]))
            table.setdefault(cond, {})[name] = f"{fa2:4.0f}/{c2:3.0f} || {fa1:4.1f}/{c1:3.0f}"
    print(pd.DataFrame(table).T.to_string())

    print("\nTest anında artırma:")
    for name in candidates[:2]:
        s1, s2, fold = scan.read(name)
        for label, views in TTA.items():
            ix = [scan.names.index(v) for v in views]
            q = s2[:, ix].mean(1)
            auc2 = np.mean([roc_auc_score(scan.y2[fold == k], q[fold == k]) for k in range(FOLDS)])
            catch = (q[scan.y2 == 1] >= np.quantile(q[scan.y2 == 0], .9)).mean()
            auc1 = []
            for k, gen in enumerate(GENERATORS):
                m = (scan.y1 == 0) | (scan.generator == gen)
                auc1.append(roc_auc_score(scan.y1[m], s1[m][:, ix, k].mean(1)))
            print(f"  {name:10s} {label:16s} OpenFake AUC {100 * auc2:.2f}, yakalama@%10 {100 * catch:.1f}; "
                  f"GenImage AUC {100 * np.mean(auc1):.2f}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["baseline", "crop", "rot90", "tilt", "mixed"])
