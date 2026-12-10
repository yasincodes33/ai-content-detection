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

AZAMI_BAYT = 20 * 1024 * 1024
AZAMI_PIKSEL = 120_000_000
ASGARI_KENAR = 128                  # eğitimdeki en küçük sahteler: BigGAN, 128 × 128
BICIM = {"JPEG": "JPEG", "MPO": "JPEG", "PNG": "PNG", "WEBP": "WebP", "HEIF": "HEIC"}
ACILAN = ("JPEG", "PNG", "WEBP", "HEIF")                   # MPO (telefonların çoklu JPEG'i) JPEG okuyucusuyla açılır
_T = Image.Transpose                # EXIF yönü → düzeltme (HEIC'i okuyucu kendisi düzeltir)
DUZELT = {2: _T.FLIP_LEFT_RIGHT, 3: _T.ROTATE_180, 4: _T.FLIP_TOP_BOTTOM, 5: _T.TRANSPOSE, 6: _T.ROTATE_270,
          7: _T.TRANSVERSE, 8: _T.ROTATE_90}


class GirdiHatasi(ValueError):
    """kod: bos | buyuk | bicim | bozuk | piksel | kucuk"""

    def __init__(self, kod: str):
        super().__init__(kod)
        self.kod = kod


@dataclass(frozen=True)
class Girdi:
    img: Image.Image                # RGB, düz
    bicim: str                      # JPEG | PNG | WebP | HEIC
    dondu: bool                     # EXIF yönü yüzünden çevrildi mi


def oku(veri: bytes, yon: bool = True) -> Girdi:
    if not veri:
        raise GirdiHatasi("bos")
    if len(veri) > AZAMI_BAYT:
        raise GirdiHatasi("buyuk")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                 # büyüklük aşağıda denetleniyor
            im = Image.open(io.BytesIO(veri), formats=ACILAN)
    except UnidentifiedImageError:
        raise GirdiHatasi("bicim") from None
    except Image.DecompressionBombError:
        raise GirdiHatasi("piksel") from None
    except Exception:
        raise GirdiHatasi("bozuk") from None
    with im:
        if im.width * im.height > AZAMI_PIKSEL:
            raise GirdiHatasi("piksel")
        if min(im.size) < ASGARI_KENAR:
            raise GirdiHatasi("kucuk")
        try:
            im.load()
            bicim, yonu = BICIM[im.format], im.getexif().get(0x0112, 1)
            x = im.point(lambda v: v / 256) if im.mode.startswith("I") else im      # 16 bit gri PNG
            x = x.convert("L").convert("RGB") if x is not im else im.convert("RGB")
            dondu = yon and yonu in DUZELT
            if dondu:
                x = x.transpose(DUZELT[yonu])
        except Exception:
            raise GirdiHatasi("bozuk") from None
    return Girdi(x, bicim, dondu)


def onizleme(img: Image.Image, kenar: int = 1600) -> bytes:
    """Tarayıcının gösteremediği biçimler (HEIC) için JPEG önizleme."""
    k = img.copy()
    k.thumbnail((kenar, kenar))
    b = io.BytesIO()
    k.save(b, "JPEG", quality=88)
    return b.getvalue()
