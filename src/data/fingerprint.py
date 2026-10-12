import hashlib
import io
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, JpegImagePlugin
from scipy.fft import dctn

from src.config import ROOT, generators
from src.data.jpeg_info import IJG_TABLES, SAMPLING_NAMES
from src.data.listing import list_images
from src.utils import Progress

THUMB = 32  # pHash için gri tonlamalı küçük görüntü


def phash(gray32: np.ndarray) -> str:
    """32x32 gri görüntünün DCT'sinin sol üst 8x8 bloğu (DC hariç medyana göre) → 64 bit (16 haneli onaltılık metin)."""
    d = dctn(gray32.astype(np.float32), norm="ortho")[:8, :8].flatten()
    bits = d > np.median(d[1:])
    return f"{sum(1 << i for i, b in enumerate(bits) if b):016x}"


def fingerprint(path) -> dict:
    data = open(path, "rb").read()
    out = {"md5": hashlib.md5(data).hexdigest(), "bytes": len(data)}
    try:
        with Image.open(io.BytesIO(data)) as im:
            out["mode"] = im.mode
            out["format"] = im.format
            out["width"], out["height"] = im.size
            # Dosya üst verisi: piksel modeli görmez, ama metadata tabanlı bir ayırıcı görebilir
            out["exif"] = int(bool(im.info.get("exif")))
            out["icc"] = int(bool(im.info.get("icc_profile")))
            out["progressive"] = int(bool(im.info.get("progressive") or im.info.get("progression")))
            if im.format == "JPEG":
                table = sorted(im.quantization[0])
                out["quality"] = next((q for q, ref in IJG_TABLES.items() if ref == table), None)
                out["subsampling"] = SAMPLING_NAMES[JpegImagePlugin.get_sampling(im)]
            im.draft("RGB", (THUMB * 4, THUMB * 4))  # JPEG'i küçültülmüş çöz (hızlı)
            rgb = np.asarray(im.convert("RGB").resize((64, 64), Image.BILINEAR), dtype=np.float32)
        gray = rgb.mean(axis=2)
        g32 = np.asarray(Image.fromarray(gray.astype(np.uint8)).resize((THUMB, THUMB), Image.BILINEAR))
        out.update(
            phash=phash(g32),
            mean=round(float(gray.mean()), 2),         # ortalama parlaklık
            std=round(float(gray.std()), 2),           # kontrast; ~0 ise tek renk
            black_frac=round(float((gray < 10).mean()), 4),
            color_std=round(float(rgb.std(axis=2).mean()), 2),  # ~0 ise renksiz (gri)
        )
    except Exception as e:  # okunamayan görüntü
        out["error"] = str(e)[:200]
    return out


def run(out_dir, workers: int | None = None):
    os.makedirs(out_dir, exist_ok=True)
    for gen in generators():
        for split in ("train", "val"):
            for cls in ("ai", "nature"):
                dst = os.path.join(out_dir, f"{gen}_{split}_{cls}.csv")
                if os.path.exists(dst):
                    print(f"atlandı (var): {dst}", flush=True)
                    continue
                files = list_images(gen, split, cls)
                prog = Progress(len(files), f"{gen}/{split}/{cls}", every_sec=30)
                rows = [None] * len(files)

                def work(i):
                    rows[i] = fingerprint(files[i])
                    return i

                with ThreadPoolExecutor(workers or os.cpu_count()) as ex:
                    for _ in ex.map(work, range(len(files)), chunksize=64):
                        prog.update()
                df = pd.DataFrame(rows)
                df.insert(0, "file", [p.name for p in files])
                df.insert(0, "cls", cls)
                df.insert(0, "split", split)
                df.insert(0, "generator", gen)
                df.to_csv(dst + ".tmp", index=False)
                os.replace(dst + ".tmp", dst)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "fingerprints_v1"))
