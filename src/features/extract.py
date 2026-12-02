"""Özellik çıkarımı: manifest → features/<backbone>/<ön işleme>/<görünüm>/<bölüm>/

Klasör içeriği:
  <key>.npy   [N, D] float16; satır sırası = rows.csv = manifestteki sıra. Anahtarlar: L{katman}_{cls|avg},
              CLIP'te ayrıca proj. keys verilirse yalnız o anahtarlar yazılır (disk için; §8.23).
  done.npy    [N] bool; yarıda kalan çıkarım kaldığı yerden devam eder (aynı klasöre yeniden çalıştırmak yeterli).
  rows.csv    split, generator, family, cls, label, imagenet_class, stem, path
  card.json   deney kartı: model ve revizyon, hassasiyet, ön işleme, görünüm, kütüphane sürümleri, süre, hatalar.

Komut satırı (gece işleri için, depo kökünden):
  python -m src.features.extract --backbone dinov3_l16 --split fit dev --view clean
  python -m src.features.extract --backbone dinov3_l16 --split test_official --view g6_jpeg95
      --manifest configs/splits/v2_g1.csv --image-root "D:/Bitirme Projesi/GenImage" --keys L18_avg L23_avg L24_avg

backbones (dolayısıyla transformers) yalnızca fonksiyonların içinde içe aktarılır: Windows'ta DataLoader işçileri
ana modülü yeniden içe aktardığından üst düzey içe aktarma her işçinin açılışını onlarca saniye uzatır.
"""
import argparse
import json
import os
import time
import warnings
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.format import open_memmap
from torch.utils.data import DataLoader, Subset

from src.config import ROOT, load_config
from src.features.degradations import POST, VIEWS
from src.features.preprocess import ImageDataset, Preprocess
from src.utils import Progress

ROW_COLS = ["split", "generator", "family", "cls", "label", "imagenet_class", "stem", "path"]
MINI = ROOT / "configs" / "splits" / "mini_v2.csv"


def feature_dir(backbone: str, prep: str, view: str, split: str, root=None) -> Path:
    return Path(root or load_config()["paths"]["features"]) / backbone / prep / view / split


def _versions():
    import PIL
    import torchvision
    import transformers
    return {"torch": torch.__version__, "torchvision": torchvision.__version__,
            "transformers": transformers.__version__, "Pillow": PIL.__version__, "numpy": np.__version__}


def _flush(mm, done, path):
    for a in mm.values():
        a.flush()
    np.save(path, done)


def _key_dims(bb, keys):
    dims = bb.dims()
    if keys is None:
        return dims
    bad = [k for k in keys if k not in dims]
    if bad:
        raise ValueError(f"bilinmeyen anahtar(lar): {bad}; {bb.name} anahtarları: {list(dims)}")
    return {k: dims[k] for k in dims if k in keys}     # backbone sırası korunur


def extract_split(m: pd.DataFrame, bb: "Backbone", prep: Preprocess, view: str, image_root: Path,
                  target: Path, batch=32, workers=8, seed=42, keys=None):
    """Tek bölümün özelliklerini çıkarır. m: o bölümün manifest satırları (sıra korunur).
    keys: yazılacak anahtarlar (None = hepsi). Yarıda kalan klasör aynı anahtarlarla sürdürülmeli."""
    dims = _key_dims(bb, keys)
    card_path = target / "card.json"
    if card_path.exists():
        old_keys = json.loads(card_path.read_text(encoding="utf-8")).get("keys")
        if old_keys is not None and old_keys != list(dims):
            raise ValueError(f"{target}: klasördeki anahtarlar {old_keys}, istenen {list(dims)}")
    target.mkdir(parents=True, exist_ok=True)
    m = m.reset_index(drop=True)
    n, sp = len(m), target / "rows.csv"
    if sp.exists():
        if not pd.read_csv(sp)["path"].equals(m["path"]):
            raise ValueError(f"{target}: satır sırası manifestle uyuşmuyor; başka bir klasör seçin ya da bunu silin")
    else:
        m[ROW_COLS].to_csv(sp, index=False)

    mm = {}
    for k, d in dims.items():
        p = target / f"{k}.npy"
        mm[k] = open_memmap(p, mode="r+") if p.exists() else open_memmap(p, mode="w+", dtype=np.float16, shape=(n, d))
    tp = target / "done.npy"
    done = np.load(tp) if tp.exists() else np.zeros(n, dtype=bool)
    remaining = np.flatnonzero(~done)
    tag = f"{bb.name}/{prep.tag}/{view}/{m['split'].iloc[0]}"
    if len(remaining) == 0:
        print(f"{tag}: zaten tamam ({n:,})")
        return

    ds = ImageDataset([str(image_root / p) for p in m["path"]], m["path"], prep, view, seed)
    dl = DataLoader(Subset(ds, remaining), batch_size=batch, num_workers=workers, pin_memory=True,
                    prefetch_factor=4 if workers else None)
    errors, pr, t0 = [], Progress(len(remaining), tag, every_sec=30), time.time()
    t1, n1 = None, 0
    for j, (x, idx, ok) in enumerate(dl):
        if t1 is None:                                  # ilk batch işçi açılışını içerir; kararlı hız ondan sonra
            t1, n1 = time.time(), len(idx)
        out = bb.safe_call(x)
        idx, ok = idx.numpy(), ok.numpy()
        for k in mm:
            mm[k][idx] = out[k].cpu().numpy()
        done[idx[ok]] = True
        errors += idx[~ok].tolist()
        pr.update(len(idx))
        if j % 50 == 49:
            _flush(mm, done, tp)
    _flush(mm, done, tp)
    t2 = time.time()
    duration, steady = t2 - t0, (len(remaining) - n1) / (t2 - t1) if len(remaining) > n1 else None

    old = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else {}
    card = {
        "backbone": bb.name, "repo": bb.spec.repo, "revision": bb.revision, "precision": str(bb.spec.dtype),
        "normalization": {"mean": bb.spec.norm[0], "std": bb.spec.norm[1]},
        "keys": list(dims), "layers": list(bb.spec.layers),
        "layer_rule": "son katman final LN sonrası; ara katmanlar ham (LN yok)",
        "pooling": {"cls": "CLS token", "avg": f"patch ortalaması (CLS ve {bb.n_reg} register hariç)",
                    "proj": "CLIP görüntü gömmesi (yalnızca CLIP)"},
        "preprocess": asdict(prep), "preprocess_tag": prep.tag,
        "reading": "PIL, RGB; EXIF yönü ve ICC profili uygulanmaz",
        "view": view, "view_steps": VIEWS[view], "view_after_geometry": view in POST, "seed": seed,
        "split": m["split"].iloc[0], "n": n, "done": int(done.sum()),
        "errors": sorted(set(old.get("errors", [])) - set(np.flatnonzero(done).tolist()) | set(errors)),
        "duration_s": round(old.get("duration_s", 0) + duration, 1), "startup_s": round(t1 - t0, 1),
        "steady_images_per_s": round(steady, 1) if steady else None,
        "batch": batch, "workers": workers, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "versions": _versions(), "date": datetime.now().isoformat(timespec="seconds"),
    }
    card_path.write_text(json.dumps(card, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    if errors:
        warnings.warn(f"{tag}: {len(errors)} dosya okunamadı (card.json → errors)")


def extract_features(backbone, splits=("fit", "dev", "test"), views=("clean",), prep: Preprocess | None = None,
                     manifest=MINI, image_root=None, out_root=None, batch=32, workers=None, seed=None,
                     keys=None):
    """Manifestteki bölümler × görünümler için özellik çıkarır; model bir kez yüklenir."""
    from src.features.backbones import Backbone
    cfg = load_config()
    bb = backbone if isinstance(backbone, Backbone) else Backbone(backbone)
    prep = prep or Preprocess("rc", bb.spec.res)
    man = manifest if isinstance(manifest, pd.DataFrame) else pd.read_csv(manifest, low_memory=False)
    image_root = Path(image_root or cfg["paths"]["mini"])
    workers = min(4, (os.cpu_count() or 2) - 2) if workers is None else workers  # her işçi CUDA DLL'leriyle ~1 GB taahhüt eder
    seed = cfg["seed"] if seed is None else seed
    for g in views:
        for b in splits:
            target = feature_dir(bb.name, prep.tag, g, b, out_root)
            extract_split(man[man["split"] == b], bb, prep, g, image_root, target, batch, workers, seed, keys)
    return bb


def load_features(path, keys=None):
    """(özellikler {anahtar: [N, D] memmap}, satırlar DataFrame). Eksik satır varsa uyarır."""
    k = Path(path)
    card = json.loads((k / "card.json").read_text(encoding="utf-8"))
    done = np.load(k / "done.npy")
    if not done.all():
        warnings.warn(f"{k}: {(~done).sum()} satır eksik")
    X = {a: np.load(k / f"{a}.npy", mmap_mode="r") for a in (keys or card["keys"])}
    return X, pd.read_csv(k / "rows.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Donuk backbone özellik çıkarımı")
    ap.add_argument("--backbone", nargs="+", required=True)
    ap.add_argument("--split", nargs="+", default=["fit", "dev", "test"])
    ap.add_argument("--view", nargs="+", default=["clean"])
    ap.add_argument("--mode", default="rc", choices=["rc", "cc", "squish"])
    ap.add_argument("--res", type=int, default=None, help="varsayılan: backbone'un çözünürlüğü")
    ap.add_argument("--mid", type=int, default=None)
    ap.add_argument("--interp", default="bicubic", choices=["bicubic", "bilinear"])
    ap.add_argument("--manifest", default=str(MINI))
    ap.add_argument("--image-root", default=None, help="manifestteki path sütununun kökü (varsayılan: paths.mini)")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--keys", nargs="+", default=None, help="yalnız bu anahtarları yaz (varsayılan: hepsi)")
    a = ap.parse_args()
    from src.features.backbones import Backbone
    for name in a.backbone:
        bb = Backbone(name)
        oi = Preprocess(a.mode, a.res or bb.spec.res, a.interp, a.mid)
        extract_features(bb, a.split, a.view, oi, a.manifest, a.image_root, a.out_root, a.batch, a.workers,
                         keys=a.keys)
        del bb
        torch.cuda.empty_cache()
