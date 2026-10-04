"""JPEG başlık analizi: format, kalite (IJG tablosu eşleşmesi), renk örneklemesi, mod."""
from PIL import Image, JpegImagePlugin

STD_LUMA = [16, 11, 10, 16, 24, 40, 51, 61,   12, 12, 14, 19, 26, 58, 60, 55,
            14, 13, 16, 24, 40, 57, 69, 56,   14, 17, 22, 29, 51, 87, 80, 62,
            18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
            49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
SAMPLING_NAMES = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0", -1: "bilinmiyor"}
IJG_TABLES = {
    q: sorted(min(max((v * (5000 // q if q < 50 else 200 - 2 * q) + 50) // 100, 1), 255)
              for v in STD_LUMA)
    for q in range(1, 101)
}


def jpeg_info(path):
    """(format, kalite, renk örneklemesi, renk modu). Sadece başlığı okur."""
    try:
        with Image.open(path) as im:
            if im.format != "JPEG":
                return im.format, None, None, im.mode
            table = sorted(im.quantization[0])
            q = next((q for q, ref in IJG_TABLES.items() if ref == table), None)
            return "JPEG", q, SAMPLING_NAMES[JpegImagePlugin.get_sampling(im)], im.mode
    except Exception:
        return "HATA", None, None, None
