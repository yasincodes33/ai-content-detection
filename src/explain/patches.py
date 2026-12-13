"""Yama ızgarası yardımcıları (XAI, §8.28): sıralar, maskeler, yama ölçüleri, satır bazlı AUC ve Spearman. torch gerekmez.

Model girdisi 256 × 256, yama 16 × 16 → 16 × 16 = 256 yama; yama no = satır × 16 + sütun (DINOv3'ün sırası).
"""
import numpy as np
from scipy.ndimage import gaussian_filter, laplace
from scipy.stats import rankdata

GRID, PS = 16, 16
NP = GRID * GRID


def luma(img):
    """uint8 [H, W, 3] → parlaklık float64 [H, W] (BT.601)."""
    return np.asarray(img, dtype=np.float64) @ np.array([0.299, 0.587, 0.114])


def tiles(a):
    """[256, 256(, C)] → [256 yama, 16 × 16 × C]."""
    a = np.asarray(a)
    c = 1 if a.ndim == 2 else a.shape[2]
    return a.reshape(GRID, PS, GRID, PS, c).transpose(0, 2, 1, 3, 4).reshape(NP, -1)


def lap_energy(img):
    """Yama içi ortalama |Laplace| (ince doku), [256]."""
    return tiles(np.abs(laplace(luma(img), mode="reflect"))).mean(1)


def patch_stats(img):
    """Yama başına ince doku (log ortalama |Laplace|), kontrast (parlaklığın std'si), ortalama parlaklık."""
    t = tiles(luma(img))
    return {"texture": np.log(lap_energy(img) + 1e-3), "contrast": t.std(1), "brightness": t.mean(1)}


def abs_diff(a, b):
    """Yama başına ortalama |a − b|, [256]."""
    return tiles(np.abs(np.asarray(a, np.int16) - np.asarray(b, np.int16))).mean(1)


def blur(img, sigma=8.0):
    """Kanal başına Gauss bulanıklığı, uint8."""
    x = np.stack([gaussian_filter(np.asarray(img, np.float64)[..., c], sigma) for c in range(3)], -1)
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def order_desc(v):
    """Yüksekten düşüğe yama sırası (kararlı: eşitlikte küçük yama no önce)."""
    return np.argsort(-np.asarray(v), kind="stable")


def center_order():
    """Merkeze en yakın yamadan uzağa."""
    c = np.arange(GRID) - (GRID - 1) / 2
    return order_desc(-(c[:, None] ** 2 + c[None, :] ** 2).ravel())


def top_mask(order, k):
    """Sıranın ilk k yaması, bool [256]."""
    m = np.zeros(NP, bool)
    m[np.asarray(order)[:k]] = True
    return m


def block_mask(r, c, n):
    """Sol üst yaması (r, c) olan n × n yamalık blok, bool [256]."""
    if not (0 <= r <= GRID - n and 0 <= c <= GRID - n):
        raise ValueError(f"blok ızgaranın dışında: {r}, {c}, {n}")
    m = np.zeros((GRID, GRID), bool)
    m[r:r + n, c:c + n] = True
    return m.ravel()


def occlusion_masks(n=8):
    """n × n örtme bloğu, bool [n², 256]."""
    s = GRID // n
    return np.stack([block_mask(i * s, j * s, s) for i in range(n) for j in range(n)])


def to_pixels(m):
    """bool [..., 256] → [..., 256, 256]."""
    m = np.asarray(m)
    g = m.reshape(*m.shape[:-1], GRID, GRID)
    return g.repeat(PS, -2).repeat(PS, -1)


def auc_rows(score, mask):
    """Satır başına AUC: maskenin içindeki yamalar dışındakilerden yüksek mi. score, mask: [N, 256]."""
    mask = np.asarray(mask, bool)
    r = rankdata(score, axis=1)
    n1 = mask.sum(1)
    n0 = mask.shape[1] - n1
    return ((r * mask).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def spearman_rows(a, b):
    """Satır başına Spearman. a, b: [N, 256]."""
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra -= ra.mean(1, keepdims=True)
    rb -= rb.mean(1, keepdims=True)
    return (ra * rb).sum(1) / np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
