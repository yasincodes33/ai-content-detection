"""W3-I: 600 istemlik Qwen eğitim bölümünün (M2 + D1) A2 görünümlerinden DINOv3 özellikleri.

Pilotta çıkarılan 200 istem yeniden kullanılır; küçük bir örnek yeniden hesaplanıp karşılaştırılır.
Yarıda kalırsa aynı komutla kaldığı yerden sürer.

    python experiments/g3w3/w3i_extract.py --repo . --project "D:/Bitirme Projesi"
"""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

LAYERS = ("L18_avg", "L23_avg", "L24_avg")
PILOT_ARM = 1            # train_A1_A2_A1R.npy içinde A2'nin sırası
CHECK_ROWS = 48


def open_array(path, shape, dtype):
    if path.exists():
        array = np.load(path, mmap_mode="r+")
        assert array.shape == shape and array.dtype == dtype
        return array
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--project", type=Path, required=True, help="GenImage ve ai-content-detection klasörlerinin kökü")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path[:0] = [str(repo), str(repo / "experiments/g3w3")]
    import torch
    from src.features.backbones import Backbone
    from w3e_augmentation import plan_for, read_training_image, render_views

    results, cache, pilot = (repo / p for p in ("results/g3w3/w3i", "features/g3w3/w3i", "features/g3w3/w3g"))
    results.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(repo / "results/g3w3/w3d/dataset_M2_D1.csv")
    rows = rows[rows.split.eq("train")].sort_values("path").reset_index(drop=True)
    assert len(rows) == 21_600 and rows.path.is_unique and rows.y.value_counts().eq(10_800).all()
    rows[["pair_id", "prompt_id", "model", "content_domain", "y", "path", "sha256"]].to_csv(
        results / "w3i_train_rows.csv", index=False)
    smallest_side = pd.read_csv(repo / "results/g3w3/w3e/w3e_shared_bounds.csv").set_index("pair_id").shared_short_bound

    features = open_array(cache / "train_A2.npy", (len(rows), 2, 3072), np.float16)
    done = open_array(cache / "train_A2_done.npy", (len(rows),), np.uint8)
    backbone = Backbone("dinov3_l16")

    def render(i):
        row = SimpleNamespace(**rows.iloc[i].to_dict())
        image = read_training_image(args.project, row)
        row.width, row.height = image.size
        return [np.asarray(view) for view in render_views(image, plan_for(row, "A2", int(smallest_side[row.pair_id])))]

    def extract(pictures):
        parts = []
        for start in range(0, len(pictures), args.batch):
            batch = torch.from_numpy(np.stack(pictures[start:start + args.batch])).permute(0, 3, 1, 2).contiguous()
            output = backbone.safe_call(batch)
            parts.append(torch.cat([output[layer] for layer in LAYERS], 1).cpu().numpy())
        matrix = np.concatenate(parts)
        assert np.isfinite(matrix).all()
        return matrix

    pilot_rows = pd.read_csv(pilot / "train_rows.csv")
    assert np.load(pilot / "train_done.npy").all()
    pilot_features = np.load(pilot / "train_A1_A2_A1R.npy", mmap_mode="r")
    target = pd.Series(np.arange(len(rows)), index=rows.path).loc[pilot_rows.path].to_numpy()
    assert (rows.sha256.to_numpy()[target] == pilot_rows.sha256.to_numpy()).all()

    started = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        sample = np.random.default_rng(42).choice(len(pilot_rows), CHECK_ROWS, replace=False)
        fresh = extract([view for views in pool.map(render, target[sample]) for view in views])
        saved = np.asarray(pilot_features[sample, PILOT_ARM], np.float32).reshape(-1, 3072)
        largest_difference = float(np.abs(fresh.astype(np.float32) - saved).max())
        print("pilot özellikleriyle en büyük fark", largest_difference, flush=True)
        if largest_difference > .02:
            raise ValueError("Pilot özellikleri yeniden üretilemedi.")
        features[target] = pilot_features[:, PILOT_ARM]
        done[target] = 1

        pending = np.flatnonzero(done == 0)
        for start in range(0, len(pending), 2 * args.batch):
            ids = pending[start:start + 2 * args.batch]
            matrix = extract([view for views in pool.map(render, ids) for view in views])
            features[ids] = matrix.reshape(len(ids), 2, 3072)
            features.flush()
            done[ids] = 1
            done.flush()
            if start % (2 * args.batch * 20) == 0:
                print(f"{int(done.sum())} / {len(rows)}  ({time.monotonic() - started:.0f} sn)", flush=True)

    assert done.all()
    report = dict(images=len(rows), views=2 * len(rows), reused_images=len(pilot_rows),
                  largest_difference_from_pilot=largest_difference, revision=backbone.revision, layers=LAYERS,
                  seconds=round(time.monotonic() - started, 1), feature_sha256=file_hash(cache / "train_A2.npy"))
    (results / "w3i_feature_protocol.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
