"""Yüklenen dosya → model girdisi (§8.33). Dosya yalnız bellekte açılır; diske hiçbir şey yazılmaz. torch gerekmez.

Biçim, dosya adından değil içerikten anlaşılır (telefonlar HEIC dosyasına .jpg adı verebiliyor). EXIF yönü uygulanır: Yan
çekilmiş telefon fotoğrafı modele de kullanıcının gördüğü gibi, düz verilir (eğitim görüntüleri de düz). ICC profili,
eğitim hattındaki gibi, uygulanmaz.
"""
import io
import warnings
from dataclasses import dataclass

import pillow_heif
from PIL import Image, UnidentifiedImageError

pillow_heif.register_heif_opener(thumbnails=False)

MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 120_000_000
MIN_SIDE = 128                      # eğitimdeki en küçük yapay zekâ görüntüleri: BigGAN, 128 × 128
FORMATS = {"JPEG": "JPEG", "MPO": "JPEG", "PNG": "PNG", "WEBP": "WebP", "HEIF": "HEIC"}
OPENABLE = ("JPEG", "PNG", "WEBP", "HEIF")          # MPO (telefonların çoklu JPEG'i) JPEG okuyucusuyla açılır
EXIF_ORIENTATION = 0x0112
_T = Image.Transpose                # EXIF yönü → düzeltme (HEIC'i okuyucu kendisi düzeltir)
ORIENTATION_FIX = {2: _T.FLIP_LEFT_RIGHT, 3: _T.ROTATE_180, 4: _T.FLIP_TOP_BOTTOM, 5: _T.TRANSPOSE, 6: _T.ROTATE_270,
                   7: _T.TRANSVERSE, 8: _T.ROTATE_90}


class InputError(ValueError):
    """code: empty | too_large | unsupported_format | damaged | too_many_pixels | too_small"""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class Photo:
    img: Image.Image                # RGB, düz
    file_format: str                # JPEG | PNG | WebP | HEIC
    rotated: bool                   # EXIF yönü yüzünden çevrildi mi


def open_image(data: bytes) -> Image.Image:
    """Dosyanın başlığını okur; piksel verisi henüz açılmaz."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                 # büyüklük ayrıca denetleniyor
            return Image.open(io.BytesIO(data), formats=OPENABLE)
    except UnidentifiedImageError:
        raise InputError("unsupported_format") from None
    except Image.DecompressionBombError:
        raise InputError("too_many_pixels") from None
    except Exception:
        raise InputError("damaged") from None


def to_rgb(im: Image.Image) -> Image.Image:
    if im.mode.startswith("I"):                             # 16 bit gri PNG
        return im.point(lambda v: v / 256).convert("L").convert("RGB")
    return im.convert("RGB")


def read_photo(data: bytes, fix_orientation: bool = True) -> Photo:
    if not data:
        raise InputError("empty")
    if len(data) > MAX_BYTES:
        raise InputError("too_large")
    with open_image(data) as im:
        if im.width * im.height > MAX_PIXELS:
            raise InputError("too_many_pixels")
        if min(im.size) < MIN_SIDE:
            raise InputError("too_small")
        try:
            im.load()
            file_format, orientation = FORMATS[im.format], im.getexif().get(EXIF_ORIENTATION, 1)
            img = to_rgb(im)
            rotated = fix_orientation and orientation in ORIENTATION_FIX
            if rotated:
                img = img.transpose(ORIENTATION_FIX[orientation])
        except Exception:
            raise InputError("damaged") from None
    return Photo(img, file_format, rotated)


def make_preview(img: Image.Image, side: int = 1600) -> bytes:
    """Tarayıcının gösteremediği biçimler (HEIC) için JPEG önizleme."""
    small = img.copy()
    small.thumbnail((side, side))
    out = io.BytesIO()
    small.save(out, "JPEG", quality=88)
    return out.getvalue()
