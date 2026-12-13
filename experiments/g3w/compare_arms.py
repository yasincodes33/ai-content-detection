"""Kolların eşleştirilmiş karşılaştırması (geliştirme): M farkı ve %95 güven aralığı, skorun boyutla ilişkisi.

    python -I experiments/g3w/compare_arms.py A1 A4
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001
from scipy.stats import spearmanr  # noqa: E402


def main(arms):
    sys.stdout.reconfigure(encoding="utf-8")
    dev = E.load_dev()
    models = {"G3": E.load_linear(E.G3_PARAMS)} | {a: E.load_linear(E.RESULTS / f"arm_{a}.npz") for a in arms}
    scores = {name: dev.score_linear(*wb) for name, wb in models.items()}
    results = {name: E.evaluate(dev, s) for name, s in scores.items()}
    photo_real = dev.photos_y == 0
    for name, s in scores.items():
        rho = [spearmanr(size[m], x[m])[0] for size, x, m in (
            (dev.reddit_short, s["reddit"], dev.real), (dev.reddit_short, s["reddit"], ~dev.real),
            (dev.photos_short, s["photos"], photo_real))]
        E.print_result(name, results[name])
        print("   boyut–skor ρ: Reddit gerçek {:+.3f}, Reddit YZ {:+.3f}, OF gerçek {:+.3f}".format(*rho))
    names = list(results)
    for i, a in enumerate(names):
        for b in names[:i]:
            print(f"{a} − {b}: ΔM {E.ci_text(*E.paired_difference(results[a], results[b]))}")


if __name__ == "__main__":
    main(sys.argv[1:])
