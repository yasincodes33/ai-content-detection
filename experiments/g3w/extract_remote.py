"""Hugging Face'teki parquet dosyalarından akışla özellik çıkarımı (§8.38). Görüntüler diske yazılmaz.

    python -I experiments/g3w/extract_remote.py reddit_train
Satır listesi: results/g3w/<küme>.csv (build_remote_manifests.py). Çıktı: features/g3w/<küme>.npy (DINOv3),
<küme>_clip.npy (CLIP gömmesi; fotoğraf mı çizim mi ayrımı için) ve <küme>_info.csv (boyut, biçim).
Yarım kalırsa aynı komutla kaldığı yerden sürer.
"""
import argparse
import hashlib
import io
import json
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from experiments.g3w.extract_features import MAX_PENDING, Writer, to_input  # noqa: E402
from experiments.g3w.paths import FEATURES, RESULTS, ROOT  # noqa: E402
from src.features import transforms as T  # noqa: E402

HUB = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{file}"
# raw: düz okunan görüntü. İkinci sıradakiler bugünkü tarif, "crop_" ile başlayanlar iki kopyası da kırpılmış tarif.
VIEWS = ["raw", "jpeg", "crop_same_scale", "rotate90", "crop_jpeg", "crop_rotate90"]
EVAL_VIEWS = ["raw"]
SEED_TAGS = {v: f"g3w2_{v}" for v in VIEWS}
SAVE_EVERY = 500
DOWNLOAD_THREADS = 4
RETRIES = 6
CLIP_RES = 224


# --- Görünümler (işçi süreçleri) ---

def make_view(upright, equalized, view, key):
    rng = T.rng_for(SEED_TAGS[view], key)
    if view == "raw":
        return upright
    if view == "jpeg":
        return T.aug_jpeg_only(equalized, rng)
    if view == "crop_same_scale":
        return T.crop_same_scale(equalized, rng)
    if view == "rotate90":
        return T.aug_rot90(equalized, rng)
    if view == "crop_jpeg":
        return T.aug_jpeg_only(T.crop_same_scale(equalized, rng), rng)
    if view == "crop_rotate90":
        return T.aug_rot90(T.crop_same_scale(equalized, rng), rng)
    raise ValueError(f"bilinmeyen görünüm: {view}")


def render(job):
    """(sıra, bayt, anahtar, JPEG kalitesi, kroma, görünümler) → (sıra, dizi, (genişlik, yükseklik, biçim), hata)

    Kalite ve kroma yalnız JPEG olmayan görüntülere uygulanır: sınıflar arası dosya biçimi farkı silinsin.
    """
    index, data, key, quality, subsampling, views = job
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = im.format
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGBA")
                flat = Image.new("RGBA", im.size, (255, 255, 255, 255))
                upright = Image.alpha_composite(flat, im).convert("RGB")
            else:
                upright = ImageOps.exif_transpose(im).convert("RGB")
        if min(upright.size) < 200:
            return index, None, None, f"{key}: kısa kenar {min(upright.size)}"
        equalized = upright if fmt == "JPEG" else T.jpeg(upright, quality, subsampling)
        out = np.stack([np.asarray(to_input(make_view(upright, equalized, v, key), "rc", 256)) for v in views])
        return index, out, (*upright.size, fmt), None
    except Exception as e:          # tek bozuk dosya bütün çıkarımı durdurmasın
        return index, None, None, f"{key}: {type(e).__name__}: {e}"


# --- İndirme ---

def read_row_group(url, group, column):
    """Bir satır grubunun görüntü baytları."""
    import fsspec
    import pyarrow.parquet as pq
    for attempt in range(RETRIES):
        try:
            fs = fsspec.filesystem("https", client_kwargs={"headers": {"User-Agent": "python-client"}},
                                   skip_instance_cache=True)
            with fs.open(url, block_size=2 ** 22, cache_type="readahead") as f:
                values = pq.ParquetFile(f, pre_buffer=False).read_row_group(group, columns=[column]).column(0)
                return [v["bytes"] if isinstance(v, dict) else v for v in values.to_pylist()]
        except Exception as e:
            print(f"   yeniden denenecek ({attempt + 1}): {type(e).__name__}: {str(e)[:80]}", flush=True)
            time.sleep(5 * (attempt + 1))
    return None


def read_file(url):
    """Tek bir görüntü dosyası (parquet olmayan kümeler)."""
    import requests
    for attempt in range(RETRIES):
        try:
            reply = requests.get(url, headers={"User-Agent": "python-client"}, timeout=120)
            reply.raise_for_status()
            return [reply.content]
        except Exception as e:
            print(f"   yeniden denenecek ({attempt + 1}): {type(e).__name__}: {str(e)[:80]}", flush=True)
            time.sleep(5 * (attempt + 1))
    return None


def stream(rows):
    """Satırların (sıra, bayt, anahtar) üçlüleri; gruplar birkaç iş parçacığıyla indirilir."""
    out, stop = queue.Queue(maxsize=150), object()

    def fetch(group):
        (repo, revision, file, row_group, column), part = group
        url = HUB.format(repo=repo, revision=revision, file=file)
        values = read_file(url) if column == "file" else read_row_group(url, row_group, column)
        for index, position, key in zip(part.index, part.row_in_group, part.key):
            if values is not None and values[position] is not None:
                out.put((index, values[position], key))

    def run():
        groups = list(rows.groupby(["repo", "revision", "file", "row_group", "column"], sort=False))
        with ThreadPoolExecutor(DOWNLOAD_THREADS) as pool:
            for future in [pool.submit(fetch, g) for g in groups]:
                future.result()
        out.put(stop)

    threading.Thread(target=run, daemon=True).start()
    while (item := out.get()) is not stop:
        yield item


# --- Çıkarım ---

class ClipWriter(Writer):
    """DINOv3'ün yanında ilk görünümün CLIP gömmesini de yazar."""

    def __init__(self, target, n, views, batch):
        super().__init__(target, n, views, batch)
        from src.features.backbones import Backbone
        self.clip, self.clip_file = Backbone("clip_l14"), Path(f"{target}_clip.npy")
        self.Z = np.load(self.clip_file) if self.clip_file.exists() else np.zeros((n, 768), np.float16)
        self.clip_images, self.clip_rows = [], []

    def add(self, index, views):
        super().add(index, views)
        self.clip_images.append(views[0])
        self.clip_rows.append(index)
        if len(self.clip_images) == self.batch:
            self.run_clip()

    def run_clip(self):
        x = self.torch.from_numpy(np.stack(self.clip_images)).permute(0, 3, 1, 2).to("cuda").float()
        x = self.torch.nn.functional.interpolate(x, CLIP_RES, mode="bicubic", antialias=True).clamp(0, 255).byte()
        self.Z[self.clip_rows] = self.clip.safe_call(x)["proj"].cpu().numpy()
        self.clip_images, self.clip_rows = [], []

    def save(self):
        if self.clip_images:
            self.run_clip()
        np.save(self.clip_file, self.Z)
        super().save()


def jpeg_pool():
    """OpenFake eğitimindeki gerçek JPEG'lerin (kalite, kroma) çiftleri."""
    import pandas as pd
    rows = pd.read_csv(RESULTS / "openfake_train_rows.csv")
    real = rows[(rows.label == "real") & rows.q.notna()]
    return [(int(q), int(s) if s in (0, 1, 2) else 2) for q, s in zip(real.q, real.ss)]


def pick(pool, key):
    return pool[int(hashlib.md5(f"42:esit:{key}".encode()).hexdigest()[:8], 16) % len(pool)]


def main():
    import pandas as pd
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--limit", type=int, help="yalnız ilk N satır (deneme)")
    parser.add_argument("--eval", action="store_true", help="yalnız düz görünüm (sınav kümesi)")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)

    rows = pd.read_csv(RESULTS / f"{args.name}.csv")[:args.limit]
    views, pool_jpeg = EVAL_VIEWS if args.eval else VIEWS, jpeg_pool()
    target = FEATURES / (f"{args.name}_sample" if args.limit else args.name)
    info_file = Path(f"{target}_info.csv")
    writer = ClipWriter(target, len(rows), views, batch=32)
    todo = rows[~writer.done]
    total, start, errors = len(todo), time.time(), []
    print(f"{args.name}: kalan {total}/{len(rows)}", flush=True)
    slots, info = threading.Semaphore(MAX_PENDING), []

    def jobs():
        for index, data, key in stream(todo):
            slots.acquire()
            yield (index, data, key, *pick(pool_jpeg, key), views)

    def save():
        writer.save()
        if info:
            frame = pd.DataFrame(info, columns=["key", "w", "h", "fmt"])
            frame.to_csv(info_file, mode="a", header=not info_file.exists(), index=False)
            info.clear()

    with Pool(args.workers) as pool:
        for count, (index, images, shape, error) in enumerate(pool.imap_unordered(render, jobs(), chunksize=1), 1):
            slots.release()
            if error:               # açılamayan ya da çok küçük: özelliği sıfır kalır, eğitime girmez
                errors.append(error)
                writer.pending.append(index)
                continue
            writer.add(index, images)
            info.append((rows.key[index], *shape))
            if count % SAVE_EVERY == 0:
                save()
                minutes = (time.time() - start) / 60
                print(f"{args.name} {count}/{total} {minutes:.1f} dk, hata {len(errors)}", flush=True)
    save()
    missing = writer.close()        # indirilemeyen grup varsa yarım dosya kalır; aynı komut kaldığı yerden sürer
    Path(f"{target}.json").write_text(json.dumps(dict(views=views, errors=errors, missing=missing, n=len(rows)),
                                                 ensure_ascii=False), encoding="utf-8")
    print(f"BİTTİ {args.name}: {len(rows)} satır, eksik {missing}, hatalı {len(errors)}, "
          f"{(time.time() - start) / 60:.1f} dk", errors[:3], flush=True)


if __name__ == "__main__":
    main()
