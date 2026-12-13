"""En çok yanılan geliştirme görüntüleri (E3): yanlış alarm ve kaçan YZ için kontrol sayfaları.

    python -I experiments/g3w/error_sheets.py <model.npz> <çıktı klasörü>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001
import io  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from PIL import Image, ImageDraw, ImageOps  # noqa: E402

from experiments.g3w.paths import REDDIT_PARQUET  # noqa: E402

COLS, ROWS, CELL = 8, 5, 190
SIZE_BINS = [0, 600, 1024, 1600, 2500, 1e5]


def main(model_path, out_dir):
    sys.stdout.reconfigure(encoding="utf-8")
    X, views, rows = E.load_set("reddit_dev")
    X = X[:, views.index("raw")]
    rows["score"], rows["score_g3"] = E.linear_scores(X, *E.load_linear(model_path)), E.linear_scores(
        X, *E.load_linear(E.G3_PARAMS))
    rows.to_csv(E.RESULTS / "reddit_dev_scores.csv", index=False)
    real, still = rows[rows.source == "reddit_real"], rows[rows.source == "reddit_still"]
    threshold = np.quantile(real.score, .9)
    by_size = (rows.score >= threshold).groupby([rows.source, pd.cut(rows.short_side, SIZE_BINS)], observed=True)
    print(f"eşik {threshold:.2f}\n", by_size.agg(["mean", "size"]).round(3))

    n = COLS * ROWS
    picks = {"false_alarms": real.sort_values("score", ascending=False).head(n),
             "missed_ai": still.sort_values("score").head(n)}
    place = {row: (name, pos, score) for name, part in picks.items()
             for pos, (row, score) in enumerate(zip(part.row_index, part.score))}
    sheets = {name: Image.new("RGB", (COLS * CELL, ROWS * CELL)) for name in picks}
    row = 0
    for batch in pq.ParquetFile(REDDIT_PARQUET).iter_batches(batch_size=32, columns=["image"]):
        for image in batch.column("image").to_pylist():
            if row in place:
                name, pos, score = place[row]
                thumb = ImageOps.pad(Image.open(io.BytesIO(image["bytes"])).convert("RGB"), (CELL - 2, CELL - 2))
                ImageDraw.Draw(thumb).text((4, 4), f"{score:.1f}", fill=(255, 60, 60))
                sheets[name].paste(thumb, (pos % COLS * CELL, pos // COLS * CELL))
            row += 1
    for name, sheet in sheets.items():
        sheet.save(Path(out_dir) / f"{name}.png")


if __name__ == "__main__":
    main(*sys.argv[1:3])
