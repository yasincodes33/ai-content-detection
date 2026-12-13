"""G3-W2'nin son modeli (§8.38): GenImage 256 bin × 2 kopya + seçilen kolun yeni verisi × 2 kopya, 5 ağın ortalaması.

    python -I experiments/g3w/train_final_mlp.py B2t
Çıktı: results/g3w/params_g3w2.npz. Varsa üzerine yazmaz.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402

from experiments.g3w.train_final import fill, final_blocks, second_copy_rows, second_labels  # noqa: E402
from experiments.g3w.train_mlp_arms import EPOCHS_FILE, MLP, load_new_copies, report  # noqa: E402
from src.models.logistic import standardize_inplace  # noqa: E402
from src.models.mlp import fit_mlp, load_ensemble, mlp_scores, save_ensemble  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
OUTPUT = E.RESULTS / "params_g3w2.npz"


def training_data(arm):
    """(X, y, ağırlık). GenImage: JPEG kopyası 256 bin + ikinci kopya (kırpma / döndürme) 256 bin."""
    import pandas as pd
    train = pd.read_csv(E.MAIN_FEATURES / "jpeg_only" / "train_v2" / "rows.csv", usecols=["label"]).label.values
    second = second_labels(train)
    copies, n = load_new_copies(arm), len(train)
    new = copies[0]
    y = np.r_[train, second, new.new_y, new.new_y]
    w_genimage = np.full(2 * n, (1 - E.PHI) / 2)
    w_new = E.new_data_weights(new.new_y, new.new_source, E.PHI, n) / 2
    genimage = itertools.islice(final_blocks(), _genimage_block_count(n))
    X = fill(itertools.chain(genimage, (c.new for c in copies)), len(y))
    return X, y, np.r_[w_genimage, w_new, w_new]


def _genimage_block_count(n):
    """final_blocks'un sonundaki iki A4 kopyası dışındaki parçalar (yeni veri burada kolunkiyle değişiyor)."""
    from src.models.logistic import CHUNK
    sizes = [n] + [len(r) for r in second_copy_rows()]
    return sum(-(-size // CHUNK) for size in sizes)


def main(arm):
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT.name} zaten var, üzerine yazılmaz.")
    dev, epochs = E.load_dev(), json.loads(EPOCHS_FILE.read_text(encoding="utf-8"))
    X, y, weight = training_data(arm)
    mean, std = standardize_inplace(X)
    print(X.shape, f"{epochs} tur", flush=True)
    nets, weight = [], weight / weight.mean()
    for seed in SEEDS:
        nets.append(fit_mlp(X, y, weight, seed=seed, epochs=epochs, **MLP))
        E.print_result(f"tohum {seed}", E.evaluate(dev, dev.score(lambda Z: mlp_scores(nets[-1], Z, mean, std))))
    save_ensemble(OUTPUT, nets, mean, std, arm=arm, epochs=epochs, phi=E.PHI)
    report(f"G3-W2 ({arm}, {len(nets)} ağ)", dev, dev.score(load_ensemble(OUTPUT)))
    print("SHA256", hashlib.sha256(OUTPUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1])
