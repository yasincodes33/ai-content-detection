"""Keşif (dondurmadan sonra, yalnız geliştirme): daha çok veri mi, doğrusal olmayan başlık mı?

    python -I experiments/g3w/probe_head.py curve | mlp
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001
import numpy as np  # noqa: E402

from src.models.logistic import fit_logistic, standardize_inplace  # noqa: E402

C = .01
SHARES = ((.125, 1), (.25, 1), (.5, 1), (1, 1), (1, .25), (1, .5), (.25, .25), (.5, .5))    # (YZ payı, gerçek payı)
MLP = {256: dict(epochs=4, lr=1e-3, weight_decay=.1), 1024: dict(epochs=4, lr=5e-4, weight_decay=.3)}
SEEDS = (0, 1)


def report(name, dev, scores):
    E.print_result(name, E.evaluate(dev, scores))
    still, video = (E.catch_rate(scores["reddit"], m, dev.real, .1) for m in (dev.still, dev.video))
    print(f"   yanlış alarm %10'da yakalama: duran %{100 * still:.0f}, video %{100 * video:.0f}", flush=True)


def learning_curve(dev, copies, X, y, mean, std):
    """Yeni verinin bir kısmıyla eğitim (toplam ağırlık sabit)."""
    n, new_y, new_source = len(copies[0].genimage_y), copies[0].new_y, copies[0].new_source
    u = np.random.default_rng(7).random(len(new_y))
    for ai_share, real_share in SHARES:
        keep = u < np.where(new_y == 1, ai_share, real_share)
        w_new = np.zeros(len(new_y))
        w_new[keep] = E.new_data_weights(new_y[keep], new_source[keep], E.PHI, n) / 2
        weight = np.tile(np.r_[np.full(n, (1 - E.PHI) / 2), w_new], 2)
        used = weight > 0
        coef, intercept, _, _ = fit_logistic(X[used], y[used], weight[used], C)
        w = coef / std
        report(f"YZ %{100 * ai_share:g}, gerçek %{100 * real_share:g}", dev, dev.score_linear(w, intercept - w @ mean))


def mlp(dev, copies, X, y, mean, std):
    from src.models.mlp import fit_mlp, mlp_scores
    weight = E.stack_weights(copies, E.PHI, len(copies[0].genimage_y))
    weight = weight / weight.mean()
    for hidden, options in MLP.items():
        runs = []
        for seed in SEEDS:
            net = fit_mlp(X, y, weight, hidden=hidden, seed=seed, **options)
            runs.append(dev.score(lambda Z: mlp_scores(net, Z, mean, std)))
        report(f"MLP {hidden} ({len(SEEDS)} tohum)", dev, {k: np.mean([r[k] for r in runs], 0) for k in runs[0]})


def main(mode):
    sys.stdout.reconfigure(encoding="utf-8")
    dev, copies = E.load_dev(), E.load_arm("A4")
    X, y, _ = E.stack(copies, E.PHI)
    mean, std = standardize_inplace(X)
    {"curve": learning_curve, "mlp": mlp}[mode](dev, copies, X, y, mean, std)


if __name__ == "__main__":
    main(sys.argv[1])
