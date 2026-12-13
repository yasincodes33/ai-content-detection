"""Üç parça (E4) ve EXIF yönü (E4b) sınaması (§8.35).

    python -I experiments/g3w/three_crop_test.py A4
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001
import numpy as np  # noqa: E402

CORNERS = ["top_left", "bottom_right"]


class Scorer:
    """Geliştirme kümelerini tek görünümle ya da üç görünümün ortalamasıyla skorlar."""

    def __init__(self):
        self.sets = {name: E.load_set(name) for name in ("reddit_dev", "openfake_dev", "fodb_dev", "val_4k")}
        self.of_keep = (self.sets["openfake_dev"][2].model != E.BROKEN_MODEL).values
        self.fodb_keep = (self.sets["fodb_dev"][2].source == "fodb_orig").values

    def view(self, name, view, model):
        X, views, _ = self.sets[name]
        return E.linear_scores(X[:, views.index(view)], *model)

    def average(self, name, first, model, three):
        return np.mean([self.view(name, v, model) for v in [first] + (CORNERS if three else [])], 0)

    def all(self, model, three):
        photos = np.r_[self.average("openfake_dev", "raw", model, three)[self.of_keep],
                       self.average("fodb_dev", "upright", model, three)[self.fodb_keep]]
        return dict(reddit=self.average("reddit_dev", "raw", model, three), photos=photos,
                    val=self.average("val_4k", "raw", model, three))


def main(arms):
    sys.stdout.reconfigure(encoding="utf-8")
    scorer, dev = Scorer(), E.load_dev()
    dev.val_y = scorer.sets["val_4k"][2].y.values           # bu sınamada 4 binlik alt küme
    fodb_rows = scorer.sets["fodb_dev"][2]
    sideways = scorer.fodb_keep & (fodb_rows.exif != 1).values
    models = {"G3": E.load_linear(E.G3_PARAMS)} | {a: E.load_linear(E.RESULTS / f"arm_{a}.npz") for a in arms}
    for name, model in models.items():
        scores = {three: scorer.all(model, three) for three in (False, True)}
        results = {three: E.evaluate(dev, s) for three, s in scores.items()}
        print(f"\n{name}: üç parça − tek: ΔM {E.ci_text(*E.paired_difference(results[True], results[False]))}")
        for three, s in scores.items():
            E.print_result("   üç parça" if three else "   tek", results[three])
            for fa in (.2, .1, .05):
                still, video = (E.catch_rate(s["reddit"], m, dev.real, fa) for m in (dev.still, dev.video))
                print(f"      yanlış alarm %{100 * fa:.0f}: duran %{100 * still:.0f}, video %{100 * video:.0f}")
        raw, upright = (scorer.view("fodb_dev", v, model)[sideways] for v in ("raw", "upright"))
        threshold = np.quantile(scores[False]["reddit"][dev.real], .9)
        print(f"   EXIF: {sideways.sum()} yan görüntüde yanlış alarm: yan %{100 * (raw >= threshold).mean():.0f}, "
              f"düzeltilmiş %{100 * (upright >= threshold).mean():.0f}")


if __name__ == "__main__":
    main(sys.argv[1:])
