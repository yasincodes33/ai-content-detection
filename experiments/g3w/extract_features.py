"""G3-W görüntülerinden DINOv3 özellikleri (§8.35). Yarım kalırsa aynı komutla kaldığı yerden sürer.

    python -I experiments/g3w/extract_features.py openfake_train
    python -I experiments/g3w/extract_features.py reddit_dev --res 512
"""
import argparse
import io
import json
import os
import sys
import threading
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from experiments.g3w.own_photos import INDEX, photo_paths  # noqa: E402
from experiments.g3w.paths import (FEATURES, FODB_ZIP, GENIMAGE, OPENFAKE_DIR, OWN_PHOTOS, REDDIT_PARQUET,  # noqa: E402
                                   RESULTS, ROOT)
from src.features import transforms as T  # noqa: E402

try:
    import pillow_heif
    pillow_heif.register_heif_opener(thumbnails=False)
except ImportError:
    pass

TRAIN_VIEWS = ["raw", "jpeg", "crop_resized", "crop_same_scale", "rotate90"]
VIEWS = {
    "openfake_train": TRAIN_VIEWS,
    "fodb_train": TRAIN_VIEWS,
    "openfake_dev": ["raw", "equalized", "top_left", "bottom_right"],
    "fodb_dev": ["raw", "upright", "top_left", "bottom_right"],
    "reddit_dev": ["raw", "top_left", "bottom_right"],
    "val_4k": ["raw", "top_left", "bottom_right"],
    "genimage_64k": ["crop_resized", "crop_same_scale", "rotate90"],
    "genimage_rest_crop": ["crop_same_scale"],
    "genimage_rest_rotate": ["rotate90"],
    "openfake_test": ["upright"],
    "fodb_test": ["upright"],
    "own60": ["upright"],
}
# Yüksek çözünürlük denemesi: rc = kısa kenarı küçült, cc = özgün pikselden ortayı kes
HIGH_RES_TRAIN, HIGH_RES_EVAL = ["rc_jpeg", "cc_jpeg"], ["rc_upright", "cc_upright"]
HIGH_RES_VIEWS = {
    "openfake_train": HIGH_RES_TRAIN, "fodb_train": HIGH_RES_TRAIN, "genimage_8k": HIGH_RES_TRAIN,
    "openfake_dev": HIGH_RES_EVAL, "fodb_dev": HIGH_RES_EVAL, "reddit_dev": HIGH_RES_EVAL, "val_4k": HIGH_RES_EVAL,
}
# Rastgele görünümlerin tohum etiketleri (kayıtlı özellikler bunlarla üretildi; değiştirilmez)
SEED_TAGS = {"jpeg": "g3w_jpeg", "crop_resized": "g3w_kirpY", "crop_same_scale": "g3w_kirpB", "rotate90": "g3w_don"}
GENIMAGE_SETS = {"genimage_64k", "genimage_8k", "genimage_rest_crop", "genimage_rest_rotate", "val_4k"}
KEYS = ("L18_avg", "L23_avg", "L24_avg")
SAVE_EVERY = 500
MAX_PENDING = 24                    # bellekte bekleyen görüntü sınırı


# --- Görünümler (işçi süreçleri) ---

def make_view(raw, upright, equalized, view, key):
    if view == "raw":
        return raw
    if view == "upright":
        return upright
    if view == "equalized":
        return equalized
    if view == "top_left":
        return T.crop_fraction(upright, 0, 0, .5, .5)
    if view == "bottom_right":
        return T.crop_fraction(upright, .5, .5, 1, 1)
    rng = T.rng_for(SEED_TAGS[view], key)
    if view == "jpeg":
        return T.aug_jpeg_only(equalized, rng)
    if view == "crop_resized":
        return T.aug_crop(equalized, rng)
    if view == "crop_same_scale":
        return T.crop_same_scale(equalized, rng)
    if view == "rotate90":
        return T.aug_rot90(equalized, rng)
    raise ValueError(f"bilinmeyen görünüm: {view}")


def to_input(img, mode, res):
    """rc: kısa kenarı res'e getir, ortayı kes. cc: küçültmeden ortayı kes (küçükse büyüt)."""
    if mode == "rc" or min(img.size) < res:
        img = T.resize_short(img, res)
    return T.center_crop(img, res)


def render(job):
    """(sıra, dosya yolu ya da bayt, anahtar, eşitleme kalitesi, kroma, görünümler, res) → (sıra, dizi, hata)"""
    index, source, key, quality, subsampling, views, res = job
    try:
        with Image.open(io.BytesIO(source) if isinstance(source, bytes) else source) as im:
            raw = im.convert("RGB")
            rotated = im.getexif().get(T.EXIF_ORIENTATION, 1) not in (0, 1)
            upright = ImageOps.exif_transpose(im).convert("RGB") if rotated else raw
        equalized = T.jpeg(upright, quality, subsampling) if quality else upright
        out = np.empty((len(views), res, res, 3), np.uint8)
        for j, view in enumerate(views):
            mode, name = view.split("_", 1) if view[:3] in ("rc_", "cc_") else ("rc", view)
            out[j] = np.asarray(to_input(make_view(raw, upright, equalized, name, key), mode, res))
        return index, out, None
    except Exception as e:          # tek bozuk dosya bütün çıkarımı durdurmasın
        return index, None, f"{key}: {type(e).__name__}: {e}"


# --- Görüntü kaynakları ---

def iter_parquet(path, wanted, id_column=None):
    """wanted: satır numarası → (sıra, anahtar). Yalnız istenen satırları verir."""
    import pyarrow.parquet as pq
    columns, row = ["image"] + ([id_column] if id_column else []), 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32, columns=columns):
        images = batch.column("image").to_pylist()
        ids = batch.column(id_column).to_pylist() if id_column else [None] * len(images)
        for image, row_id in zip(images, ids):
            if row in wanted:
                index, key = wanted[row]
                if id_column is not None and row_id != key:
                    raise ValueError(f"Beklenen satır: {key}, okunan: {row_id}")
                yield index, image["bytes"], key
            row += 1


def iter_images(name, rows, done, photos=None):
    """(sıra, yol ya da bayt, anahtar); bitmiş satırlar atlanır."""
    todo = rows[~done]
    if name in GENIMAGE_SETS:
        for index, path, key in zip(todo.index, todo.path, todo.key):
            yield index, str(GENIMAGE / path), key
    elif name == "own60":
        if photos is None:
            photos = photo_paths(OWN_PHOTOS, INDEX, rows.key.tolist())
        for index, key in zip(todo.index, todo.key):
            yield index, photos[index], key
    elif name.startswith("fodb"):
        with zipfile.ZipFile(FODB_ZIP) as z:
            for index, key in zip(todo.index, todo.key):
                yield index, z.read(key), key
    elif name == "reddit_dev":
        yield from iter_parquet(REDDIT_PARQUET, _wanted(todo), id_column="row_id")
    else:
        for file, part in todo.groupby("file", sort=True):
            yield from iter_parquet(OPENFAKE_DIR / f"{file}.parquet", _wanted(part))


def _wanted(rows):
    return {r: (i, k) for i, r, k in zip(rows.index, rows.row_index, rows.key)}


# --- Çıkarım ---

class Writer:
    """Görüntüleri gruplayıp modele verir, özellikleri yarım dosyaya yazar."""

    def __init__(self, target, n, views, batch):
        import torch
        from src.features.backbones import Backbone
        self.torch, self.batch, self.target = torch, batch, target
        torch.cuda.set_per_process_memory_fraction(.6)
        self.backbone = Backbone("dinov3_l16")
        self.part, self.done_file = Path(f"{target}.part.npy"), Path(f"{target}.part_done.npy")
        resume = self.done_file.exists()
        self.X = np.lib.format.open_memmap(self.part, mode="r+" if resume else "w+", dtype=np.float16,
                                           shape=(n, len(views), 3072))
        self.done = np.load(self.done_file) if resume else np.zeros(n, bool)
        self.images, self.slots, self.pending = [], [], []

    def add(self, index, views):
        for j, img in enumerate(views):
            self.images.append(img)
            self.slots.append((index, j))
            if len(self.images) == self.batch:
                self.run()
        self.pending.append(index)

    def run(self):
        x = self.torch.from_numpy(np.stack(self.images)).permute(0, 3, 1, 2).contiguous()
        out = self.backbone.safe_call(x)
        features = self.torch.cat([out[k] for k in KEYS], 1).cpu().numpy()
        for (index, j), f in zip(self.slots, features):
            self.X[index, j] = f
        self.images.clear()
        self.slots.clear()

    def save(self):
        if self.images:
            self.run()
        self.done[self.pending] = True
        self.pending.clear()
        self.X.flush()
        np.save(self.done_file, self.done)

    def close(self):
        """Hepsi bittiyse yarım dosyayı asıl adına taşır; eksik satır sayısını döndürür."""
        self.save()
        missing = int((~self.done).sum())
        self.X._mmap.close()
        if not missing:
            os.replace(self.part, f"{self.target}.npy")
            os.remove(self.done_file)
        return missing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--limit", type=int, help="yalnız ilk N satır (deneme)")
    parser.add_argument("--res", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    import pandas as pd

    rows = pd.read_csv(RESULTS / f"{args.name}.csv")
    # Deneme çalıştırmalarında da önce özgün 60 satırın tamamı doğrulanır.
    photos = photo_paths(OWN_PHOTOS, INDEX, rows.key.tolist()) if args.name == "own60" else None
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit pozitif olmalı")
    rows = rows[:args.limit]
    views = (VIEWS if args.res == 256 else HIGH_RES_VIEWS)[args.name]
    folder = FEATURES if args.res == 256 else FEATURES.with_name(f"g3w_{args.res}")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (f"{args.name}_sample" if args.limit else args.name)     # deneme, asıl dosyanın üstüne yazmasın
    if args.name == "own60" and Path(f"{target}.npy").exists():
        raise FileExistsError("Tamamlanmış S1 özelliklerinin üzerine yazılmaz.")
    writer = Writer(target, len(rows), views, batch=32 if args.res == 256 else 8)
    total, start, errors = int((~writer.done).sum()), time.time(), []
    print(f"{args.name}: kalan {total}/{len(rows)}", flush=True)

    slots = threading.Semaphore(MAX_PENDING)

    def jobs():
        for index, source, key in iter_images(args.name, rows, writer.done.copy(), photos):
            slots.acquire()
            yield (index, source, key, int(rows.target_quality[index]), int(rows.target_subsampling[index]),
                   views, args.res)

    with Pool(args.workers) as pool:
        for count, (index, images, error) in enumerate(pool.imap_unordered(render, jobs(), chunksize=1), 1):
            slots.release()
            if error:
                errors.append(error)
                continue
            writer.add(index, images)
            if count % SAVE_EVERY == 0:
                writer.save()
                minutes = (time.time() - start) / 60
                print(f"{args.name} {count}/{total} {minutes:.1f} dk, hata {len(errors)}", flush=True)

    missing = writer.close()
    info = dict(views=views, errors=errors, missing=missing, n=len(rows))
    Path(f"{target}.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
    print(f"BİTTİ {args.name}: {len(rows)} satır, eksik {missing}, {(time.time() - start) / 60:.1f} dk", errors[:3],
          flush=True)


if __name__ == "__main__":
    main()
