"""Artırma taramasının özellikleri (§8.34). Yarım kalırsa aynı komutla sürer.

    python -I experiments/augmentation_scan/extract_features.py genimage_dev conditions
    python -I experiments/augmentation_scan/extract_features.py genimage_fit train
"""
import json
import os
import threading
import time
from multiprocessing import Pool
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from src.features import transforms as T  # noqa: E402

BATCH, SAVE_EVERY, MAX_PENDING = 24, 100, 20
WORKERS = int(os.environ.get("WORKERS", "6"))


def image_rows(name):
    import pandas as pd

    from experiments.augmentation_scan.common import MAIN_FEATURES, ROOT
    data = ROOT.parent
    if name == "openfake_dev":
        rows = pd.read_csv(MAIN_FEATURES / "clean" / "g7d_K0" / "rows.csv")
        rows = rows[rows.generator.isin(["of_gercek", "of_yz"])]
        return rows.assign(file=f"{data}/deney_g7d/" + rows.path)
    split, per_class = {"genimage_dev": ("dev", 100), "genimage_fit": ("fit", 500)}[name]
    rows = pd.read_csv(ROOT / "configs" / "splits" / "mini_v2.csv")
    rows = rows[rows.split == split].groupby(["generator", "label"]).sample(per_class, random_state=42).sort_index()
    return rows.assign(file=f"{data}/GenImage_mini_v2/" + rows.path)


def main(name, kind):
    sys.stdout.reconfigure(encoding="utf-8")
    import torch

    from experiments.augmentation_scan.common import FEATURES, KEYS, ROOT
    from src.features.backbones import Backbone
    os.chdir(ROOT)
    FEATURES.mkdir(parents=True, exist_ok=True)
    rows = image_rows(name)
    names = list(T.CONDITIONS if kind == "conditions" else T.TRAIN_OPS)
    target = FEATURES / f"{name}__{kind}"
    part, info_file = Path(f"{target}.part.npy"), Path(f"{target}.part_info.npy")
    resume = info_file.exists()
    X = np.lib.format.open_memmap(part, mode="r+" if resume else "w+", dtype=np.float16,
                                  shape=(len(rows), len(names), 3072))
    info = np.load(info_file) if resume else np.zeros((len(rows), 3), int)     # genişlik, yükseklik, EXIF yönü
    torch.cuda.set_per_process_memory_fraction(.36)
    backbone = Backbone("dinov3_l16")
    images, slots, finished, errors, start = [], [], [], [], time.time()

    def run():
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()
        out = backbone.safe_call(x)
        for (i, j), f in zip(slots, torch.cat([out[k] for k in KEYS], 1).cpu().numpy()):
            X[i, j] = f
        images.clear()
        slots.clear()

    def save():
        if images:
            run()
        for i, values in finished:
            info[i] = values
        finished.clear()
        X.flush()
        np.save(info_file, info)

    jobs = [(i, file, str(path), kind, names) for i, (file, path) in enumerate(zip(rows.file, rows.path))
            if info[i, 0] == 0]
    print(f"{target.name}: kalan {len(jobs)}/{len(rows)}", flush=True)
    pending = threading.Semaphore(MAX_PENDING)

    def feed():
        for job in jobs:
            pending.acquire()
            yield job

    with Pool(WORKERS) as pool:
        for count, (i, views, size, orientation, error) in enumerate(
                pool.imap_unordered(T.render_job, feed(), chunksize=1), 1):
            pending.release()
            if error:
                errors.append(error)
                continue
            finished.append((i, (*size, orientation)))
            for j, view in enumerate(views):
                images.append(view)
                slots.append((i, j))
                if len(images) == BATCH:
                    run()
            if count % SAVE_EVERY == 0:
                save()
                print(f"{target.name} {count}/{len(jobs)} {(time.time() - start) / 60:.1f} dk", flush=True)
    save()
    X._mmap.close()
    os.replace(part, f"{target}.npy")
    os.remove(info_file)
    rows["w"], rows["h"], rows["exif"] = info.T
    rows.to_csv(f"{target}.csv", index=False)
    Path(f"{target}.json").write_text(json.dumps(dict(names=names, errors=errors), ensure_ascii=False),
                                      encoding="utf-8")
    print(f"BİTTİ {target.name}: {len(rows)} satır, hata {len(errors)}, {(time.time() - start) / 60:.1f} dk")


if __name__ == "__main__":
    main(*sys.argv[1:3])
