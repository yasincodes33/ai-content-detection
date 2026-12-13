"""Karar bölgesi seçenekleri (E5; yalnız geliştirme).

    python -I experiments/g3w/choose_zones.py results/g3w/params_g3w.npz
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001
import json  # noqa: E402

import numpy as np  # noqa: E402

from experiments.g3w.g4_signal import G4Signal  # noqa: E402

TODAY = (.40541, .44449)            # bugünkü sitenin sınırları
OPTIONS = ((.10, .10), (.10, .15), (.05, .10), (.05, .15))     # (yanlış alarm, kaçırma)


def groups(dev):
    photo = dev.photos_source
    return {
        "Reddit gerçek": ("reddit", dev.real), "Reddit duran": ("reddit", dev.still),
        "Reddit video": ("reddit", dev.video), "Pexels": ("photos", photo == "pexels"),
        "LAION": ("photos", photo == "laion"), "FODB": ("photos", photo == "fodb"),
        "OF YZ": ("photos", dev.photos_y == 1), "val gerçek": ("val", dev.val_y == 0),
        "val YZ": ("val", dev.val_y == 1),
    }


def print_table(title, dev, scores, lower, upper, g4_blocks=None):
    """g4_blocks: G4'ün "gerçek" demeyi engellediği görüntüler (None: G4 kullanılmaz)."""
    print(f"\n{title}: a {lower:.2f}, b {upper:.2f}, G4 {'var' if g4_blocks else 'yok'}  (gerçek / kararsız / YZ, %)")
    for name, (part, mask) in groups(dev).items():
        ai, real = scores[part] >= upper, scores[part] <= lower
        if g4_blocks:
            real &= ~g4_blocks[part]
        print(f"   {name:15s}", *(f"{100 * z[mask].mean():5.1f}" for z in (real, ~ai & ~real, ai)))


def main(model_path):
    sys.stdout.reconfigure(encoding="utf-8")
    dev, g4 = E.load_dev(), G4Signal()
    scores = dev.score_linear(*E.load_linear(model_path))
    thresholds = json.loads((E.RESULTS.parent / "g7b" / "thresholds.json").read_text(encoding="utf-8"))
    t4 = thresholds["G"]["0.02"]["t4"]
    blocks = {part: s >= t4 for part, s in dev.score(g4).items()}
    print_table("BUGÜN (G3)", dev, dev.score_linear(*E.load_linear(E.G3_PARAMS)), *TODAY, blocks)
    real, still = scores["reddit"][dev.real], scores["reddit"][dev.still]
    for fa, miss in OPTIONS:
        print_table(f"yanlış alarm %{100 * fa:.0f} / kaçırma %{100 * miss:.0f}", dev, scores,
                    np.quantile(still, miss), np.quantile(real, 1 - fa))
    print_table("yanlış alarm %10 / kaçırma %15 + G4", dev, scores, np.quantile(still, .15), np.quantile(real, .9),
                blocks)


if __name__ == "__main__":
    main(sys.argv[1])
