"""A4'ün son modeli (§8.35).

    python -I experiments/g3w/train_final.py check   # 64 binde sklearn'le aynı sonuç mu?
    python -I experiments/g3w/train_final.py final   # GenImage 256 bin × 2 kopya + yeni veri × 2 kopya
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.models.logistic import CHUNK, fit_logistic, standardize_inplace  # noqa: E402

C_CHECK, C_FINAL = .01, .0025


def second_copy_rows():
    """GenImage'ın ikinci kopyasının satırları: 64 bin karışık, kalanı yalnız kırpma ya da yalnız döndürme."""
    return [pd.read_csv(E.RESULTS / f"{name}.csv")
            for name in ("genimage_64k", "genimage_rest_crop", "genimage_rest_rotate")]


def final_blocks():
    """Eğitim satırlarını sırayla parça parça verir (bellek için)."""
    jpeg = E.MainFeatures("jpeg_only/train_v2")
    for i in range(0, len(jpeg), CHUNK):
        yield jpeg[i:i + CHUNK]
    X, views, rows = E.load_set("genimage_64k")
    rotated = np.random.default_rng(11).random(len(rows)) < .5
    crop, turn = views.index("crop_same_scale"), views.index("rotate90")
    for i in range(0, len(rows), CHUNK):
        yield np.where(rotated[i:i + CHUNK, None], X[i:i + CHUNK, turn], X[i:i + CHUNK, crop])
    for name in ("genimage_rest_crop", "genimage_rest_rotate"):
        X, _, _ = E.load_set(name)
        for i in range(0, len(X), CHUNK):
            yield X[i:i + CHUNK, 0]
    for copy in E.load_arm("A4"):
        yield copy.new


def final_targets():
    train = pd.read_csv(E.MAIN_FEATURES / "jpeg_only" / "train_v2" / "rows.csv", usecols=["label"]).label.values
    second_y = second_labels(train)
    n = len(train)
    new = E.load_arm("A4")[0]
    w_genimage = np.full(n, (1 - E.PHI) / 2)
    w_new = E.new_data_weights(new.new_y, new.new_source, E.PHI, n) / 2
    return np.r_[train, second_y, new.new_y, new.new_y], np.r_[w_genimage, w_genimage, w_new, w_new]


def second_labels(train):
    """Her eğitim satırının ikinci kopyası bir kez ve doğru etiketle bulunmalı."""
    second, n = second_copy_rows(), len(train)
    ix, second_y = np.concatenate([r.ix for r in second]), np.concatenate([r.y for r in second])
    if not np.array_equal(np.sort(ix), np.arange(n)) or not np.array_equal(train[ix], second_y):
        raise ValueError("İkinci kopyanın sıra numaraları veya etiketleri eğitim verisiyle uyuşmuyor.")
    return second_y


def fill(blocks, n):
    X, row = np.empty((n, E.DIM), np.float32), 0
    for block in blocks:
        X[row:row + len(block)] = block
        row += len(block)
    if row != n:
        raise ValueError(f"Beklenen {n} eğitim satırından {row} tanesi dolduruldu.")
    return X


def main(mode):
    sys.stdout.reconfigure(encoding="utf-8")
    if mode not in ("check", "final"):
        raise ValueError("Kip check veya final olmalı.")
    output = E.RESULTS / "params_g3w.npz"
    if mode == "final" and output.exists():
        raise FileExistsError(output)
    dev = E.load_dev()
    g3 = E.g3_result(dev)
    E.print_result("G3", g3)
    if mode == "check":
        X, y, weight = E.stack(E.load_arm("A4"), E.PHI)
        C = C_CHECK
    else:
        y, weight = final_targets()
        X, C = fill(final_blocks(), len(y)), C_FINAL
    mean, std = standardize_inplace(X)
    coef, intercept, steps, message = fit_logistic(X, y, weight, C)
    w = coef / std
    b = intercept - w @ mean
    print(X.shape, steps, message)
    result = E.evaluate(dev, dev.score_linear(w, b))
    E.print_result(f"A4 {mode}", result)
    if mode == "check":
        old, new = dev.reddit @ np.load(E.RESULTS / "arm_A4.npz")["w"], dev.reddit @ w
        print(f"sklearn ile korelasyon {np.corrcoef(old, new)[0, 1]:.7f}")
    else:
        with output.open("xb") as stream:
            np.savez(stream, w=w, b=b, scaler_mean=mean, scaler_scale=std, coef=coef,
                     intercept=intercept, phi=E.PHI, C=C)
        print(f"val kaybı {100 * (g3['val'] - result['val']):.3f} puan (sınır {100 * E.MAX_VAL_LOSS:.1f})")


if __name__ == "__main__":
    main(sys.argv[1])
