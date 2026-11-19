"""Ön işleme: dosya → backbone girdisi (uint8, res × res). G8-1'in seçenekleri bu modülde bir boyut.

mode:
  rc      Kısa kenar → res, merkez kırpma (varsayılan). mid verilirse önce kısa kenar → mid ve mid × mid merkez kırpma,
          sonra res'e küçültme: iki taraf aynı son ölçekleme oranından geçer (G5 boyut kontrollü satır, mid = 512).
  cc      Yeniden örneklemesiz merkez kırpma; ofset JPEG 8 × 8 blok ızgarasına hizalı. Kısa kenarı res'ten küçük
          görüntülerde kısa kenar res'e büyütülür (bayrak manifestten türetilir: min(width, height) < res).
  squish  Kırpmasız, en-boy oranı gözetilmeden res × res. YALNIZCA ablasyon: en-boy kısayolunu piksellere taşır.

Ortak: PIL ile okunur ve RGB'ye çevrilir; EXIF yönü ve ICC profili uygulanmaz. Bozulma (görünüm) doğal çözünürlükte,
geometriden önce uygulanır; degradations.POST'taki görünümler (jpeg_post) geometriden sonra. Normalizasyon backbone'da yapılır (GPU'da); bu modül backbone'dan bağımsızdır.
Veri kümesi sınıfı bu modülde durur: Windows'ta DataLoader işçileri transformers'ı yüklemeden açılır.
"""
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.features.degradations import POST, apply_view

INTERP = {"bicubic": Image.Resampling.BICUBIC, "bilinear": Image.Resampling.BILINEAR}


def _resize_short(img, r, f):
    w, h = img.size
    if min(w, h) == r:
        return img
    new_size = (r, max(r, round(h * r / w))) if w <= h else (max(r, round(w * r / h)), r)
    return img.resize(new_size, f)


def _center_crop(img, r, align=1):
    w, h = img.size
    x, y = (w - r) // 2, (h - r) // 2
    if align > 1:
        x, y = x // align * align, y // align * align
    return img.crop((x, y, x + r, y + r))


@dataclass(frozen=True)
class Preprocess:
    mode: str = "rc"
    res: int = 224
    interp: str = "bicubic"
    mid: int | None = None
    align: int = 8

    def __post_init__(self):
        if self.mode not in ("rc", "cc", "squish"):
            raise ValueError(f"bilinmeyen mod: {self.mode}")

    @property
    def tag(self) -> str:
        e = f"{self.mode}{self.res}"
        if self.mid:
            e += f"_mid{self.mid}"
        if self.interp != "bicubic":
            e += f"_{self.interp}"
        return e

    def geometry(self, img: Image.Image) -> Image.Image:
        r, f = self.res, INTERP[self.interp]
        if self.mode == "squish":
            return img if img.size == (r, r) else img.resize((r, r), f)
        if self.mode == "rc":
            if self.mid:
                img = _center_crop(_resize_short(img, self.mid, f), self.mid)
            return _center_crop(_resize_short(img, r, f), r)
        if min(img.size) < r:                       # cc, küçük görüntü: büyüt + kırp
            return _center_crop(_resize_short(img, r, f), r)
        return _center_crop(img, r, self.align)


def read_rgb(path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def to_tensor(img: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1)


class ImageDataset(Dataset):
    """(uint8 tensör [3, res, res], satır no, başarılı mı). Okunamayan dosyada sıfır görüntü ve False döner."""

    def __init__(self, paths, keys, prep: Preprocess, view="clean", seed=42):
        self.paths, self.keys = list(paths), list(keys)
        self.prep, self.view, self.seed = prep, view, seed

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = read_rgb(self.paths[i])
            if self.view in POST:                   # model girdisinde: önce geometri, sonra bozulma (§8.18)
                img = apply_view(self.prep.geometry(img), self.view, self.keys[i], self.seed)
            else:
                img = self.prep.geometry(apply_view(img, self.view, self.keys[i], self.seed))
            return to_tensor(img), i, True
        except Exception:
            r = self.prep.res
            return torch.zeros(3, r, r, dtype=torch.uint8), i, False
