"""Görüntü dönüşümleri: dayanıklılık sınaması koşulları ve eğitim artırmaları (§8.34, §8.35).

- CONDITIONS: sınama koşulları. "sharpness_input" grubu model girdisine (256 px), diğerleri özgün görüntüye uygulanır.
- TRAIN_OPS: eğitim kopyası adayları. Her biri (görüntü, rng) alır ve görüntü döndürür.
- Rastgelelik görüntünün anahtarına bağlıdır (rng_for). Tohum etiketleri deneylerin koşulduğu günkü adlardır; değişirse
  aynı görüntüden başka bir kopya çıkar. Bu yüzden SEED_TAGS eski adları saklar.
- torch içe aktarılmaz: Windows'ta işçi süreçleri hızlı açılır.
"""
import hashlib
import io
import math
from typing import Callable, NamedTuple

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

BICUBIC = Image.Resampling.BICUBIC
NEAREST = Image.Resampling.NEAREST
ROTATIONS = (Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)
FONT_DIR = "C:/Windows/Fonts"
MIN_SIDE = 8                        # dönüşüm sonrası en küçük kenar
EXIF_ORIENTATION = 274
Image.MAX_IMAGE_PIXELS = None


# --- Boyut ve hattın girdisi (src/features/preprocess.py'deki rc256 ile aynı) ---

def resize_short(img, size, resample=BICUBIC):
    w, h = img.size
    if min(w, h) == size:
        return img
    new_size = (size, max(size, round(h * size / w))) if w <= h else (max(size, round(w * size / h)), size)
    return img.resize(new_size, resample)


def center_crop(img, size):
    w, h = img.size
    x, y = (w - size) // 2, (h - size) // 2
    return img.crop((x, y, x + size, y + size))


def rc256(img):
    return center_crop(resize_short(img, 256), 256)


def limit_short(img, size):
    """Kısa kenar size'dan büyükse küçültür; asla büyütmez."""
    return img if min(img.size) <= size else resize_short(img, size)


def limit_long(img, size):
    w, h = img.size
    longest = max(w, h)
    if longest <= size:
        return img
    return img.resize((max(1, round(w * size / longest)), max(1, round(h * size / longest))), BICUBIC)


def scale(img, factor, resample=BICUBIC):
    return stretch(img, factor, factor, resample)


def stretch(img, fx, fy, resample=BICUBIC):
    w, h = img.size
    return img.resize((max(MIN_SIDE, round(w * fx)), max(MIN_SIDE, round(h * fy))), resample)


def scale_cv(img, factor):
    import cv2
    cv2.setNumThreads(1)
    w, h = img.size
    size = (max(MIN_SIDE, round(w * factor)), max(MIN_SIDE, round(h * factor)))
    return Image.fromarray(cv2.resize(np.asarray(img), size, interpolation=cv2.INTER_LINEAR))


# --- Sıkıştırma ve paylaşım ---

def _reencode(img, fmt, **options):
    buf = io.BytesIO()
    img.save(buf, fmt, **options)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def jpeg(img, quality, subsampling="4:2:0"):
    return _reencode(img, "JPEG", quality=int(quality), subsampling=subsampling)


def webp(img, quality):
    return _reencode(img, "WEBP", quality=int(quality))


def whatsapp(img):
    return jpeg(limit_long(img, 1600), 75)


def instagram(img):
    w = img.size[0]
    return jpeg(img if w <= 1080 else scale(img, 1080 / w), 70)


def telegram(img):
    return jpeg(limit_long(img, 1280), 82)


# --- Geometri ---

def rotate(img, degrees, crop=True):
    """Döndürür; crop=True ise siyah köşe bırakmayan en büyük iç dikdörtgeni keser."""
    w, h = img.size
    out = img.rotate(degrees, resample=BICUBIC, expand=True)
    if not crop:
        return out
    t = math.radians(abs(degrees) % 180)
    t = math.pi - t if t > math.pi / 2 else t
    s, c = math.sin(t), math.cos(t)
    landscape = w >= h
    long_side, short_side = (w, h) if landscape else (h, w)
    if short_side <= 2 * s * c * long_side or abs(s - c) < 1e-10:
        x = .5 * short_side
        inner_w, inner_h = (x / s, x / c) if landscape else (x / c, x / s)
    else:
        q = c * c - s * s
        inner_w, inner_h = (w * c - h * s) / q, (h * c - w * s) / q
    inner_w, inner_h = max(MIN_SIDE, int(inner_w) - 2), max(MIN_SIDE, int(inner_h) - 2)
    out_w, out_h = out.size
    x, y = (out_w - inner_w) // 2, (out_h - inner_h) // 2
    return out.crop((x, y, x + inner_w, y + inner_h))


def warp_quad(img, corners):
    """corners: sol üst, sol alt, sağ alt, sağ üst (0–1 arası)."""
    w, h = img.size
    data = [v for (x, y) in corners for v in (x * w, y * h)]
    return img.transform((w, h), Image.Transform.QUAD, data, BICUBIC)


def warp_random(img, edges):
    """Dört köşeyi 8 rastgele kaydırmayla içeri çeker."""
    e = edges
    return warp_quad(img, [(e[0], e[1]), (e[2], 1 - e[3]), (1 - e[4], 1 - e[5]), (1 - e[6], e[7])])


def crop_fraction(img, x0, y0, x1, y1):
    w, h = img.size
    left, top = int(x0 * w), int(y0 * h)
    return img.crop((left, top, max(left + MIN_SIDE, int(x1 * w)), max(top + MIN_SIDE, int(y1 * h))))


def crop_same_scale(img, rng):
    """Küçültmeden rastgele kare kırpar (kenar 256–1024, log-düzgün); görüntü daha küçükse dokunmaz."""
    side = int(round(math.exp(rng.uniform(math.log(256), math.log(1024)))))
    w, h = img.size
    if side >= min(w, h):
        return img
    x, y = int(rng.integers(0, w - side + 1)), int(rng.integers(0, h - side + 1))
    return img.crop((x, y, x + side, y + side))


# --- Netlik ve renk ---

def blur(img, sigma):
    return img.filter(ImageFilter.GaussianBlur(sigma)) if sigma > 0 else img


def sharpen(img, percent, radius=2):
    return img.filter(ImageFilter.UnsharpMask(radius=radius, percent=int(percent), threshold=0))


def motion_blur(img, length=9):
    import cv2
    cv2.setNumThreads(1)
    kernel = np.full((1, length), 1 / length, np.float32)
    return Image.fromarray(cv2.filter2D(np.asarray(img), -1, kernel))


def bilateral(img):
    import cv2
    cv2.setNumThreads(1)
    return Image.fromarray(cv2.bilateralFilter(np.asarray(img), 5, 40, 40))


def add_noise(img, variance, rng):
    x = np.asarray(img, np.float32) / 255
    x = x + rng.standard_normal(x.shape, dtype=np.float32) * np.float32(math.sqrt(variance))
    return Image.fromarray((np.clip(x, 0, 1) * 255 + .5).astype(np.uint8))


def apply_lut(img, fn):
    """fn(0–1 arası değerler, kanal) → yeni değerler."""
    levels = np.arange(256) / 255
    table = []
    for channel in range(3):
        table += list((np.clip(fn(levels, channel), 0, 1) * 255 + .5).astype(int))
    return img.point(table)


def gamma(img, g):
    return apply_lut(img, lambda v, c: v ** g)


def warmth(img, k):
    return apply_lut(img, lambda v, c: v * (1 + k, 1, 1 - k)[c])


def brightness(img, k):
    return ImageEnhance.Brightness(img).enhance(k)


def contrast(img, k):
    return ImageEnhance.Contrast(img).enhance(k)


def saturation(img, k):
    return ImageEnhance.Color(img).enhance(k)


def shift_hue(img, degrees):
    hue, sat, val = img.convert("HSV").split()
    k = int(round(degrees / 360 * 256))
    hue = hue.point([(i + k) % 256 for i in range(256)])
    return Image.merge("HSV", (hue, sat, val)).convert("RGB")


def gray(img):
    return img.convert("L").convert("RGB")


def photo_filter(img):
    return apply_lut(saturation(contrast(img, .9), 1.2), lambda v, c: (v * .9 + .08) * (1.06, 1.0, .92)[c])


def vignette(img):
    mask = Image.radial_gradient("L").resize(img.size)
    mask = mask.point([int(255 * (1 - .55 * (i / 255) ** 2)) for i in range(256)])
    return Image.composite(img, Image.new("RGB", img.size), mask)


# --- Üstüne ekleme ---

def _font(name, size):
    return ImageFont.truetype(f"{FONT_DIR}/{name}", size)


def add_caption(img, text="BUNU MUTLAKA GÖR!"):
    out = img.copy()
    w, h = out.size
    font, draw = _font("arialbd.ttf", max(10, w // 14)), ImageDraw.Draw(out)
    for y in (.06, .86):
        draw.text((w / 2, h * y), text, font=font, fill="white", stroke_width=max(1, w // 300),
                  stroke_fill="black", anchor="ma")
    return out


def add_watermark(img):
    w, h = img.size
    mask = Image.new("L", (w, h), 0)
    draw, font = ImageDraw.Draw(mask), _font("arial.ttf", max(10, w // 10))
    for y in (.2, .5, .8):
        draw.text((w / 2, h * y), "© örnek foto", font=font, fill=90, anchor="mm")
    return Image.composite(Image.new("RGB", (w, h), "white"), img, mask)


def add_stickers(img):
    out = img.copy()
    w, h = out.size
    draw, m = ImageDraw.Draw(out), min(w, h)
    for x, y, r, color in ((.4, .4, .11, (255, 204, 51)), (.66, .62, .08, (234, 67, 53)),
                           (.6, .3, .06, (66, 133, 244))):
        cx, cy, q = w / 2 + (x - .5) * m, h / 2 + (y - .5) * m, r * m
        draw.ellipse((cx - q, cy - q, cx + q, cy + q), fill=color)
    return out


def add_box(img, size=.35, x=.5, y=.5):
    out = img.copy()
    w, h = out.size
    m = min(w, h)
    q = size * m / 2
    cx, cy = w / 2 + (x - .5) * m, h / 2 + (y - .5) * m
    ImageDraw.Draw(out).rectangle((cx - q, cy - q, cx + q, cy + q), fill=(0, 0, 0))
    return out


def add_border(img, width=.1, color="white"):
    return ImageOps.expand(img, int(width * min(img.size)), color)


def letterbox(img, color="black"):
    """9:16 ya da 16:9 çerçeveye sığdırır; zaten o oranda ise yanlara bant ekler."""
    w, h = img.size
    out_w, out_h = (w, round(w * 16 / 9)) if w <= h else (round(h * 16 / 9), h)
    out_w, out_h = max(out_w, w), max(out_h, h)
    if (out_w, out_h) == (w, h):
        out_w = round(w * 1.3)
    out = Image.new("RGB", (out_w, out_h), color)
    out.paste(img, ((out_w - w) // 2, (out_h - h) // 2))
    return out


def screenshot(img):
    """Telefon ekran görüntüsü: 1080 × 2340 sayfa içinde paylaşım."""
    width, height = 1080, 2340
    out = Image.new("RGB", (width, height), (255, 255, 255))
    w, h = img.size
    s = min(width / w, 1700 / h)
    small = img.resize((max(MIN_SIDE, round(w * s)), max(MIN_SIDE, round(h * s))), BICUBIC)
    out.paste(small, ((width - small.size[0]) // 2, (height - small.size[1]) // 2))
    draw, font = ImageDraw.Draw(out), _font("arial.ttf", 42)
    draw.text((60, 30), "21:47", font=font, fill="black")
    draw.text((60, 180), "kullanici_adi", font=font, fill="black")
    draw.text((60, 2100), "♥ 1.204 beğeni   Yorum yaz…", font=font, fill=(90, 90, 90))
    return out


def photo_of_screen(img, rng):
    """Ekranın fotoğrafı: hareli desen, yamukluk, bulanıklık, gürültü ve JPEG."""
    base = resize_short(img, 1080)
    w, h = base.size
    yy, xx = np.mgrid[0:h, 0:w]
    moire = 1 + .05 * np.sin(xx * 2 * np.pi / 3.3 + yy * .15) * np.sin(yy * 2 * np.pi / 3.7)
    pixels = np.asarray(base, np.float32) * moire[..., None].astype(np.float32)
    out = warp_random(Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)), rng.uniform(0, .06, 8))
    return jpeg(add_noise(gamma(blur(out, 1.0), 1.1), .0005, rng), 85)


# --- Sınama koşulları ---

class Condition(NamedTuple):
    group: str
    apply: Callable                 # (görüntü, rng) → görüntü


def _c(group, fn):
    """rng kullanmayan koşul."""
    return Condition(group, lambda img, rng: fn(img))


CONDITIONS = {
    "clean": _c("clean", lambda i: i),
    "flip": _c("geometry", ImageOps.mirror),
    "upside_down": _c("geometry", ImageOps.flip),
    "rot90": _c("geometry", lambda i: i.transpose(ROTATIONS[0])),
    "rot180": _c("geometry", lambda i: i.transpose(ROTATIONS[1])),
    "rot270": _c("geometry", lambda i: i.transpose(ROTATIONS[2])),
    "tilt5": _c("geometry", lambda i: rotate(i, 5)),
    "tilt15": _c("geometry", lambda i: rotate(i, 15)),
    "tilt45": _c("geometry", lambda i: rotate(i, 45)),
    "tilt15_black": _c("geometry", lambda i: rotate(i, 15, crop=False)),
    "trapezoid": _c("geometry", lambda i: warp_quad(i, [(.15, 0), (0, 1), (.85, 1), (1, 0)])),
    "perspective": _c("geometry", lambda i: warp_quad(i, [(.1, .05), (0, 1), (1, .92), (.88, 0)])),
    "short1024": _c("size", lambda i: limit_short(i, 1024)),
    "short512": _c("size", lambda i: limit_short(i, 512)),
    "short256": _c("size", lambda i: limit_short(i, 256)),
    "short160": _c("size", lambda i: limit_short(i, 160)),
    "half": _c("size", lambda i: scale(i, .5)),
    "half_nearest": _c("size", lambda i: scale(i, .5, NEAREST)),
    "half_cv": _c("size", lambda i: scale_cv(i, .5)),
    "double": _c("size", lambda i: scale(i, 2)),
    "narrow": _c("size", lambda i: stretch(i, .75, 1)),
    "flat": _c("size", lambda i: stretch(i, 1, .75)),
    "crop75": _c("crop", lambda i: crop_fraction(i, .125, .125, .875, .875)),
    "crop50": _c("crop", lambda i: crop_fraction(i, .25, .25, .75, .75)),
    "corner_top_left": _c("crop", lambda i: crop_fraction(i, 0, 0, .5, .5)),
    "corner_bottom_right": _c("crop", lambda i: crop_fraction(i, .5, .5, 1, 1)),
    "border": _c("overlay", add_border),
    "letterbox": _c("overlay", letterbox),
    "screenshot": _c("overlay", screenshot),
    "caption": _c("overlay", add_caption),
    "watermark": _c("overlay", add_watermark),
    "stickers": _c("overlay", add_stickers),
    "box": _c("overlay", add_box),
    "jpeg90": _c("compression", lambda i: jpeg(i, 90)),
    "jpeg70": _c("compression", lambda i: jpeg(i, 70)),
    "jpeg50": _c("compression", lambda i: jpeg(i, 50)),
    "jpeg30": _c("compression", lambda i: jpeg(i, 30)),
    "jpeg80_60": _c("compression", lambda i: jpeg(jpeg(i, 80), 60)),
    "webp75": _c("compression", lambda i: webp(i, 75)),
    "webp40": _c("compression", lambda i: webp(i, 40)),
    "whatsapp": _c("sharing", whatsapp),
    "whatsapp_x2": _c("sharing", lambda i: whatsapp(whatsapp(i))),
    "instagram": _c("sharing", instagram),
    "telegram": _c("sharing", telegram),
    "photo_of_screen": Condition("sharing", photo_of_screen),
    "blur1": _c("sharpness", lambda i: blur(i, 1)),
    "blur2": _c("sharpness", lambda i: blur(i, 2)),
    "motion_blur": _c("sharpness", motion_blur),
    "sharpen": _c("sharpness", lambda i: sharpen(i, 150)),
    "median": _c("sharpness", lambda i: i.filter(ImageFilter.MedianFilter(3))),
    "smooth": _c("sharpness", bilateral),
    "noise1": Condition("sharpness", lambda i, r: add_noise(i, .001, r)),
    "noise5": Condition("sharpness", lambda i, r: add_noise(i, .005, r)),
    "post_blur": _c("sharpness_input", lambda i: blur(i, .7)),
    "post_sharpen": _c("sharpness_input", lambda i: sharpen(i, 80, 1)),
    "post_noise": Condition("sharpness_input", lambda i, r: add_noise(i, .0005, r)),
    "post_jpeg70": _c("sharpness_input", lambda i: jpeg(i, 70)),
    "bright+": _c("color", lambda i: brightness(i, 1.3)),
    "bright-": _c("color", lambda i: brightness(i, .7)),
    "contrast+": _c("color", lambda i: contrast(i, 1.3)),
    "contrast-": _c("color", lambda i: contrast(i, .7)),
    "saturate+": _c("color", lambda i: saturation(i, 1.5)),
    "saturate-": _c("color", lambda i: saturation(i, .5)),
    "gray": _c("color", gray),
    "gamma_light": _c("color", lambda i: gamma(i, .7)),
    "gamma_dark": _c("color", lambda i: gamma(i, 1.5)),
    "warm": _c("color", lambda i: warmth(i, .12)),
    "cool": _c("color", lambda i: warmth(i, -.12)),
    "hue": _c("color", lambda i: shift_hue(i, 15)),
    "autocontrast": _c("color", lambda i: ImageOps.autocontrast(i, cutoff=1)),
    "photo_filter": _c("color", photo_filter),
    "vignette": _c("color", vignette),
}


# --- Eğitim artırmaları (temel kopya ayrıca eğitimdedir) ---

def _uniform(rng, low, high):
    return float(rng.uniform(low, high))


def _log_uniform(rng, low, high):
    return math.exp(_uniform(rng, math.log(low), math.log(high)))


def aug_jpeg_only(img, rng):
    """Bugünkü tarif: yarısına Q 30–100 JPEG."""
    return jpeg(img, int(rng.integers(30, 101))) if rng.random() < .5 else img


def aug_flip(img, rng):
    return ImageOps.mirror(img)


def aug_rot90(img, rng):
    return img.transpose(ROTATIONS[int(rng.integers(3))])


def aug_tilt(img, rng):
    return rotate(img, _uniform(rng, -20, 20))


def aug_perspective(img, rng):
    return warp_random(img, rng.uniform(0, .12, 8))


def aug_rescale(img, rng):
    return limit_short(img, int(round(_log_uniform(rng, 160, 640))))


def aug_aspect(img, rng):
    ratio = math.exp(_uniform(rng, -.29, .29))
    w, h = img.size
    size = (max(MIN_SIDE, round(w * math.sqrt(ratio))), max(MIN_SIDE, round(h / math.sqrt(ratio))))
    return img.resize(size, BICUBIC)


def aug_crop(img, rng):
    side = math.sqrt(_uniform(rng, .3, 1))
    ratio = math.sqrt(math.exp(_uniform(rng, -.29, .29)))
    w, h = min(1, side * ratio), min(1, side / ratio)
    x, y = _uniform(rng, 0, 1 - w), _uniform(rng, 0, 1 - h)
    return crop_fraction(img, x, y, x + w, y + h)


def aug_webp(img, rng):
    return webp(img, int(rng.integers(40, 96)))


def aug_reshare(img, rng):
    """İnternette bir ya da iki kez dolaşmış kopya."""
    for _ in range(1 + int(rng.random() < .4)):
        img = limit_long(img, int(rng.integers(800, 1921)))
        quality = int(rng.integers(55, 91))
        img = webp(img, quality) if rng.random() < .25 else jpeg(img, quality)
    return img


def _input_scale(img):
    """Netlik işlemlerinin şiddeti model girdisine (256 px) göre ayarlanır."""
    return max(1, min(img.size) / 256)


def aug_blur(img, rng):
    return blur(img, _uniform(rng, .3, 1.5) * _input_scale(img) * .5)


def aug_sharpen(img, rng):
    return sharpen(img, _uniform(rng, 40, 160), _input_scale(img))


def aug_noise(img, rng):
    return add_noise(img, _log_uniform(rng, .0001, .005), rng)


def aug_color(img, rng):
    for k in rng.permutation(5)[:3]:
        if k == 0:
            img = brightness(img, _uniform(rng, .7, 1.3))
        elif k == 1:
            img = contrast(img, _uniform(rng, .7, 1.3))
        elif k == 2:
            img = saturation(img, _uniform(rng, .5, 1.5))
        elif k == 3:
            img = gamma(img, math.exp(_uniform(rng, -.4, .4)))
        else:
            img = warmth(img, _uniform(rng, -.12, .12))
    return img


def aug_gray(img, rng):
    return gray(img)


def aug_overlay(img, rng):
    k = int(rng.integers(6))
    if k == 0:
        width = _uniform(rng, .04, .15)
        return add_border(img, width, ["white", "black", (230, 225, 215)][int(rng.integers(3))])
    if k == 1:
        return letterbox(img, ["black", "white"][int(rng.integers(2))])
    if k == 2:
        return screenshot(img)
    if k == 3:
        return add_caption(img)
    if k == 4:
        return add_watermark(img)
    size = _uniform(rng, .2, .4)
    x = _uniform(rng, .3, .7)
    return add_box(img, size, x, _uniform(rng, .3, .7))


MIX_POOL = (aug_flip, aug_rot90, aug_tilt, aug_perspective, aug_rescale, aug_aspect, aug_crop, aug_webp, aug_reshare,
            aug_blur, aug_sharpen, aug_noise, aug_color, aug_overlay)


def aug_mixed(img, rng):
    """Havuzdan 1–3 işlemi art arda uygular."""
    for k in rng.permutation(len(MIX_POOL))[:int(rng.integers(1, 4))]:
        img = MIX_POOL[k](img, rng)
    return img


TRAIN_OPS = {f.__name__.removeprefix("aug_"): f for f in (
    aug_jpeg_only, aug_flip, aug_rot90, aug_tilt, aug_perspective, aug_rescale, aug_aspect, aug_crop, aug_webp,
    aug_reshare, aug_blur, aug_sharpen, aug_noise, aug_color, aug_gray, aug_overlay, aug_mixed)}

# Tohum etiketleri (deneylerin koşulduğu günkü adlar; değiştirilmez)
SEED_TAGS = {
    "clean": "temiz", "flip": "ayna", "upside_down": "bas_asagi", "rot90": "don90", "rot180": "don180",
    "rot270": "don270", "tilt5": "egik5", "tilt15": "egik15", "tilt45": "egik45", "tilt15_black": "egik15_siyah",
    "trapezoid": "yamuk", "perspective": "perspektif", "short1024": "kisa1024", "short512": "kisa512",
    "short256": "kisa256", "short160": "kisa160", "half": "yari", "half_nearest": "yari_enyakin",
    "half_cv": "yari_cv", "double": "iki_kat", "narrow": "dar", "flat": "basik", "crop75": "kirp75",
    "crop50": "kirp50", "corner_top_left": "kose_sol", "corner_bottom_right": "kose_sag", "border": "cerceve",
    "letterbox": "bant", "screenshot": "ekran", "caption": "yazi", "watermark": "filigran", "stickers": "cikartma",
    "box": "kutu", "photo_of_screen": "ekran_foto", "blur1": "bulanik1", "blur2": "bulanik2",
    "motion_blur": "hareket", "sharpen": "keskin", "median": "medyan", "smooth": "puruzsuz", "noise1": "gurultu1",
    "noise5": "gurultu5", "post_blur": "post_bulanik", "post_sharpen": "post_keskin", "post_noise": "post_gurultu",
    "bright+": "parlak+", "bright-": "parlak-", "contrast+": "kontrast+", "contrast-": "kontrast-",
    "saturate+": "doygun+", "saturate-": "doygun-", "gray": "gri", "gamma_light": "gamma_acik",
    "gamma_dark": "gamma_koyu", "warm": "sicak", "cool": "soguk", "hue": "ton", "autocontrast": "otokontrast",
    "photo_filter": "filtre", "vignette": "vinyet",
    "tilt": "egik", "rescale": "olcek", "aspect": "enboy", "crop": "kirpma", "reshare": "dolasim", "blur": "bulanik",
    "noise": "gurultu", "color": "renk", "overlay": "ekleme", "mixed": "hepsi",
}


def rng_for(tag, key):
    """(etiket, görüntü anahtarı) için her koşuda aynı rastgele üreteç."""
    digest = hashlib.md5(f"42:{tag}:{key}".encode()).hexdigest()
    return np.random.default_rng(int(digest[:16], 16))


def render_condition(img, name, key):
    """Sınama koşulunu uygular ve model girdisini (256 × 256) döndürür."""
    rng, cond = rng_for(SEED_TAGS.get(name, name), key), CONDITIONS[name]
    if cond.group == "sharpness_input":
        return cond.apply(rc256(img), rng)
    return rc256(cond.apply(img, rng))


def render_train(img, name, key):
    """Eğitim artırmasını uygular ve model girdisini (256 × 256) döndürür."""
    return rc256(TRAIN_OPS[name](img, rng_for(SEED_TAGS.get(name, name), key)))


def render_job(job):
    """İşçi süreci: (sıra, yol, anahtar, "conditions" | "train", adlar) → (sıra, uint8 dizi, boyut, EXIF yönü, hata)."""
    index, path, key, kind, names = job
    render = render_condition if kind == "conditions" else render_train
    try:
        with Image.open(path) as im:
            orientation, img = im.getexif().get(EXIF_ORIENTATION, 1), im.convert("RGB")
        out = np.empty((len(names), 256, 256, 3), np.uint8)
        for j, name in enumerate(names):
            out[j] = np.asarray(render(img, name, key))
        return index, out, img.size, orientation, None
    except Exception as e:                       # tek bozuk dosya bütün çıkarımı durdurmasın
        return index, None, None, None, f"{path}: {type(e).__name__}: {e}"
