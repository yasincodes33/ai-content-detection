"""T2 (vize jürisi, renk testi): sahteyi gerçekle ton düzeyinde eşitleme. Hepsi model girdisinde (256 × 256, uint8 RGB).

- exact_hist: kanal başına birebir histogram eşleme (Coltuc, Bolon ve Chassery 2006). Pikseller her kanalda
  (değer, 3 × 3, 5 × 5, 7 × 7 komşuluk ortalaması) sırasıyla kesin sıralanır; hedefin sıralı değerleri bu sıraya atanır.
  Sonuç her kanalda hedefle birebir aynı histogramı taşır, dizilişi kaynaktan gelir. Kalan eşitlikler raster sırasıyla
  çözülür (deterministik; rastgele sıralama düz bölgelere gürültü katardı).
- block_assign: blok bazlı tam renk eşleme. Her b × b blokta sonuç, hedefin o bloktaki piksellerinin (RGB üçlüleri)
  bir permütasyonudur; permütasyon kaynağın aynı bloktaki renklerine toplam kare uzaklığı en aza indirir (optimal atama).
  Her blokta her tam renk hedefteki kadar bulunur; b = 1 hedefin kendisidir.
"""
import numpy as np
from scipy.ndimage import uniform_filter
from scipy.optimize import linear_sum_assignment

SIZES = (3, 5, 7)


def exact_hist(src, ref):
    """src'nin dizilişiyle, her kanalda ref ile birebir aynı histogramı taşıyan görüntü. src, ref: [H, W, 3] uint8."""
    src, ref = np.asarray(src), np.asarray(ref)
    assert src.shape == ref.shape and src.dtype == ref.dtype == np.uint8
    out = np.empty_like(ref)
    for c in range(3):
        s = src[..., c]
        keys = [uniform_filter(s.astype(np.float64), k, mode="reflect").ravel() for k in SIZES[::-1]] + [s.ravel()]
        order = np.lexsort(keys)                        # son anahtar birincil: değer, sonra 3 × 3, 5 × 5, 7 × 7
        o = np.empty(s.size, dtype=np.uint8)
        o[order] = np.sort(ref[..., c].ravel())
        out[..., c] = o.reshape(s.shape)
    return out


def block_assign(src, ref, b):
    """Her b × b blokta ref'in renk kümesi, src'ye en yakın dizilişle. src, ref: [H, W, 3] uint8; H, W b'ye bölünmeli."""
    src, ref = np.asarray(src), np.asarray(ref)
    H, W, _ = ref.shape
    assert src.shape == ref.shape and H % b == 0 and W % b == 0
    out = np.empty_like(ref)
    for y in range(0, H, b):
        for x in range(0, W, b):
            sb = src[y:y + b, x:x + b].reshape(-1, 3).astype(np.int32)
            rb = ref[y:y + b, x:x + b].reshape(-1, 3)
            cost = ((sb[:, None, :] - rb[None, :, :].astype(np.int32)) ** 2).sum(-1)
            i, j = linear_sum_assignment(cost)
            assert (i == np.arange(len(i))).all()
            out[y:y + b, x:x + b] = rb[j].reshape(b, b, 3)
    return out


def _codes(a):
    return a.reshape(-1, 3).astype(np.int64) @ np.array([65536, 256, 1])


def same_colors(a, ref, b=None):
    """Tam renk çoklu kümeleri eşit mi; b verilirse her b × b blokta ayrı ayrı."""
    a, ref = np.asarray(a), np.asarray(ref)
    if b is None:
        return bool((np.sort(_codes(a)) == np.sort(_codes(ref))).all())
    H, W, _ = ref.shape
    return all((np.sort(_codes(a[y:y + b, x:x + b])) == np.sort(_codes(ref[y:y + b, x:x + b]))).all()
               for y in range(0, H, b) for x in range(0, W, b))


def same_channels(a, ref):
    """Her kanalın histogramı eşit mi."""
    a, ref = np.asarray(a), np.asarray(ref)
    return all((np.bincount(a[..., c].ravel(), minlength=256) == np.bincount(ref[..., c].ravel(), minlength=256)).all()
               for c in range(3))


def closeness(a, ref):
    """a ile ref arasında: aynı konumda aynı renk oranı, ortalama |fark| (0–255), PSNR (dB)."""
    d = np.asarray(a).astype(np.int16) - np.asarray(ref).astype(np.int16)
    mse = (d.astype(np.float64) ** 2).mean()
    return {"same_pos": float((d == 0).all(-1).mean()), "mae": float(np.abs(d).mean()),
            "psnr": float(10 * np.log10(255 ** 2 / mse)) if mse > 0 else float("inf")}
