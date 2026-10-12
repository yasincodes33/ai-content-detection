"""Görüntü bozulmaları: augmentation görünümleri ve G6 test koşulları için ortak hat.

- Bozulma doğal çözünürlükte, ön işlemeden ÖNCE ve bellekte uygulanır; ara sonuç diske JPEG olarak yazılmaz.
- Gerçek ve sahteye aynı hat uygulanır. Şiddet görüntü başına deterministiktir: (seed, view, dosya yolu).
- Parametre (a, b) bir aralıktır: tamsayılar için U{a..b}, ondalıklar için U[a, b]. Sabit şiddet için a = b.
- Görünüm = adım listesi [(işlem, parametreler, olasılık)]. Adımlar sırayla, her biri kendi olasılığıyla uygulanır.
  "clean" boş listedir. Yeni görünümler (G6 koşulları, ağır zincir) H3'te VIEWS'e eklenecek.
"""
import hashlib
import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

BICUBIC = Image.Resampling.BICUBIC


def _draw(rng, bounds):
    a, b = bounds
    if isinstance(a, int) and isinstance(b, int):
        return int(rng.integers(a, b + 1))
    return float(rng.uniform(a, b))


def jpeg(img, rng, q=(30, 100), subsampling="4:2:0"):
    """PIL kodlayıcı; varsayılan kroma 4:2:0 (gerçek dünyadaki yeniden sıkıştırma)."""
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=_draw(rng, q), subsampling=subsampling)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def webp(img, rng, q=(30, 100)):
    buf = io.BytesIO()
    img.save(buf, "WEBP", quality=_draw(rng, q))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def blur(img, rng, sigma=(0.0, 3.0)):
    """Gauss bulanıklığı; PIL'de radius = standart sapma."""
    s = _draw(rng, sigma)
    return img if s <= 0 else img.filter(ImageFilter.GaussianBlur(s))


def rescale(img, rng, f=(0.5, 1.0), restore=False):
    """Bikübik ölçekleme; restore=True ise özgün boyuta geri büyütülür."""
    s = _draw(rng, f)
    w, h = img.size
    k = img.resize((max(1, round(w * s)), max(1, round(h * s))), BICUBIC)
    return k.resize((w, h), BICUBIC) if restore else k


def gaussian_noise(img, rng, var=(0.0005, 0.01)):
    """Toplamsal Gauss gürültüsü; varyans [0, 1] piksel ölçeğinde."""
    x = np.asarray(img, dtype=np.float32) / 255
    x = x + rng.normal(0.0, np.sqrt(_draw(rng, var)), x.shape).astype(np.float32)
    return Image.fromarray((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8))


def brightness(img, rng, d=(-0.2, 0.2)):
    return ImageEnhance.Brightness(img).enhance(1 + _draw(rng, d))


def contrast(img, rng, d=(-0.3, 0.3)):
    return ImageEnhance.Contrast(img).enhance(1 + _draw(rng, d))


def saturation(img, rng, c=(0.6, 1.5)):
    return ImageEnhance.Color(img).enhance(_draw(rng, c))


OPS = {f.__name__: f for f in (jpeg, webp, blur, rescale, gaussian_noise, brightness, contrast, saturation)}

VIEWS = {
    "clean": [],
    # [CS 4.1] klasik tarif: σ ~ U[0, 3] ve Q ~ U{30..100}, her biri bağımsız p = 0,5. CS iki kodlayıcı kullanıyor, biz yalnızca PIL.
    "cs_blur_jpeg": [("blur", {"sigma": (0.0, 3.0)}, 0.5), ("jpeg", {"q": (30, 100)}, 0.5)],
    # [CS Tablo 2] en yüksek mAP veren koşul: yalnızca JPEG
    "jpeg_only": [("jpeg", {"q": (30, 100)}, 0.5)],
}


def rng_of(seed, view, key):
    h = hashlib.md5(f"{seed}:{view}:{key}".encode()).hexdigest()[:16]
    return np.random.default_rng(int(h, 16))


def apply_view(img, view, key, seed):
    """Görünümün adımlarını görüntüye uygular. view: VIEWS anahtarı."""
    steps = VIEWS[view]
    if not steps:
        return img
    rng = rng_of(seed, view, key)
    for name, param, p in steps:
        if rng.random() < p:
            img = OPS[name](img, rng, **param)
    return img
