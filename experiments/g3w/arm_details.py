"""Kolların yanlış alarm ve yakalama ayrıntısı (geliştirme).

    python -I experiments/g3w/arm_details.py A1 A4
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001
import numpy as np  # noqa: E402

G3_AI_THRESHOLD = .44449            # bugünkü sitenin "yapay zekâ" sınırı


def pct(mask):
    return f"%{100 * mask.mean():.1f}"


def main(arms):
    sys.stdout.reconfigure(encoding="utf-8")
    dev = E.load_dev()
    X, views, rows = E.load_set("fodb_dev")
    orig, sideways = (rows.source == "fodb_orig").values, (rows.exif == 6).values
    g3 = dev.score_linear(*E.load_linear(E.G3_PARAMS))["reddit"]
    g3_catch = (g3[dev.still] >= G3_AI_THRESHOLD).mean()
    print(f"G3: duran YZ yakalama %{100 * g3_catch:.0f}, yanlış alarm {pct(g3[dev.real] >= G3_AI_THRESHOLD)}")
    for arm in arms:
        model = E.load_linear(E.RESULTS / f"arm_{arm}.npz")
        s = dev.score_linear(*model)
        fodb = {v: E.linear_scores(X[:, views.index(v)], *model) for v in ("raw", "upright")}
        same_catch = np.quantile(s["reddit"][dev.still], 1 - g3_catch)
        print(f"\n{arm}: G3 ile aynı yakalamada yanlış alarm {pct(s['reddit'][dev.real] >= same_catch)}, "
              f"video yakalama {pct(s['reddit'][dev.video] >= same_catch)}")
        for fa in (.2, .1, .05):
            t = np.quantile(s["reddit"][dev.real], 1 - fa)
            photos = ", ".join(f"{k} {pct(s['photos'][dev.photos_source == k] >= t)}"
                               for k in ("pexels", "laion", "fodb"))
            print(f"   Reddit yanlış alarm %{100 * fa:.0f}: duran {pct(s['reddit'][dev.still] >= t)}, "
                  f"video {pct(s['reddit'][dev.video] >= t)} | yanlış alarm: {photos} | "
                  f"OF YZ {pct(s['photos'][dev.photos_y == 1] >= t)} | "
                  f"val gerçek {pct(s['val'][dev.val_y == 0] >= t)}, YZ {pct(s['val'][dev.val_y == 1] >= t)} | "
                  f"FODB sosyal {pct(fodb['raw'][~orig] >= t)}, yan dosya {pct(fodb['raw'][orig & sideways] >= t)}, "
                  f"düzeltilmiş {pct(fodb['upright'][orig & sideways] >= t)}")


if __name__ == "__main__":
    main(sys.argv[1:])
