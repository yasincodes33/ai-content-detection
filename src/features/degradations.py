"""Görüntü bozulmaları: augmentation görünümleri ve G6 test koşulları için ortak hat.

- Bozulma doğal çözünürlükte, ön işlemeden ÖNCE ve bellekte uygulanır; ara sonuç diske JPEG olarak yazılmaz.
- Gerçek ve sahteye aynı hat uygulanır. Şiddet görüntü başına deterministiktir: (seed, view, dosya yolu).
- Parametre (a, b) bir aralıktır: tamsayılar için U{a..b}, ondalıklar için U[a, b]. Sabit şiddet için a = b.
  JPEG'in subsampling parametresi tek değer ya da seçenek listesi olabilir (listeden eşit olasılıkla seçilir).
- Görünüm = adım listesi [(işlem, parametreler, olasılık)]. Adımlar sırayla, her biri kendi olasılığıyla uygulanır.
  "clean" boş listedir.

Görünüm grupları (kod_oturumu_kararlari.md §8.1, §8.3):
- Augmentation adayları: jpeg_only, cs_blur_jpeg, jpeg_mix.
- G6 koşulları ("g6_" ile başlar, şiddet sabit, olasılık 1). G6 sözlüğü her koşulun grubunu verir:
    seen    JPEG 4:2:0 ve Gauss blur (aday augmentation'ların herhangi birinde geçen işlemler)
    unseen  WebP, küçültme, Gauss gürültüsü, parlaklık, kontrast, doygunluk
    mixed   web zinciri ve bileşik zincir (görülen ve görülmeyen işlemleri karıştırır)
  Augmentation seçimi yalnızca SELECTION koşullarıyla (dev'de) yapılır; unseen ve mixed H8'e kadar ölçülmez.
- Bileşik zincir (chain): görüntü başına havuzdan n farklı işlem rastgele sırayla, her biri havuzdaki aralıktan
  çekilen sabit şiddetle. Plan görüntüye bakmadan çekilir; chain_plan() aynı planı yeniden üretir (CSV kaydı için).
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
    """PIL kodlayıcı; varsayılan kroma 4:2:0 (gerçek dünyadaki yeniden sıkıştırma). subsampling liste ise rastgele."""
    if not isinstance(subsampling, str):
        subsampling = subsampling[int(rng.integers(len(subsampling)))]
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


# Bileşik zincir havuzu: işlem → parametre aralıkları (orta şiddet). Her görüntüde n tanesi, tekrarsız.
CHAIN_POOL = {
    "jpeg": {"q": (50, 95)},
    "webp": {"q": (50, 90)},
    "blur": {"sigma": (0.5, 2.0)},
    "rescale": {"f": (0.5, 0.9)},
    "gaussian_noise": {"var": (0.001, 0.005)},
    "brightness": {"d": (-0.2, 0.2)},
    "contrast": {"d": (-0.3, 0.3)},
    "saturation": {"c": (0.6, 1.5)},
}


def _plan(rng, n):
    names = list(CHAIN_POOL)
    order = rng.permutation(len(names))[:n]
    plan = []
    for i in order:
        name = names[i]
        fixed = {}
        for k, v in CHAIN_POOL[name].items():
            x = _draw(rng, v)
            fixed[k] = (x, x)
        plan.append((name, fixed))
    return plan


def chain(img, rng, n=1):
    """Havuzdan n farklı işlem, rastgele sırayla. Önce plan, sonra uygulama (plan görüntüden bağımsız)."""
    for name, param in _plan(rng, n):
        img = OPS[name](img, rng, **param)
    return img


OPS = {f.__name__: f for f in (jpeg, webp, blur, rescale, gaussian_noise, brightness, contrast, saturation, chain)}

VIEWS = {
    "clean": [],
    # [CS 4.1] klasik tarif: σ ~ U[0, 3] ve Q ~ U{30..100}, her biri bağımsız p = 0,5. CS iki kodlayıcı kullanıyor, biz yalnızca PIL.
    "cs_blur_jpeg": [("blur", {"sigma": (0.0, 3.0)}, 0.5), ("jpeg", {"q": (30, 100)}, 0.5)],
    # [CS Tablo 2] en yüksek mAP veren koşul: yalnızca JPEG
    "jpeg_only": [("jpeg", {"q": (30, 100)}, 0.5)],
    # §8.1: Q96 olmayan gerçeklerin profilini (düşük kalite, 4:2:0) iki sınıfa da taşır; "düşük kalite = gerçek" kuralını kırar
    "jpeg_mix": [("jpeg", {"q": (60, 100), "subsampling": ("4:4:4", "4:2:0")}, 0.5)],
}

# Model girdisinde (geometriden SONRA) uygulanan görünümler → çekilişini paylaştığı ön-geometri görünümü (§8.18).
# Aynı görüntüye aynı olasılık ve aynı kalite çekilir; iki görünüm yalnızca uygulama sırasıyla ayrılır (eşleştirilmiş).
POST = {"jpeg_post": "jpeg_only"}
VIEWS["jpeg_post"] = VIEWS["jpeg_only"]


def _tag(x):
    return f"{x:g}".replace(".", "p").replace("-", "m")


# G6 koşulları (§8.3): ad → (grup, adımlar). Şiddet sabit, olasılık 1.
G6 = {}
for q in (95, 85, 75, 65, 50, 40):
    G6[f"g6_jpeg{q}"] = ("seen", [("jpeg", {"q": (q, q)}, 1.0)])
for s in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
    G6[f"g6_blur{_tag(s)}"] = ("seen", [("blur", {"sigma": (s, s)}, 1.0)])
for q in (90, 75, 50):
    G6[f"g6_webp{q}"] = ("unseen", [("webp", {"q": (q, q)}, 1.0)])
for f in (0.75, 0.5, 0.25):
    G6[f"g6_scale{_tag(f)}"] = ("unseen", [("rescale", {"f": (f, f)}, 1.0)])
for v in (0.001, 0.005, 0.01):
    G6[f"g6_noise{_tag(v)}"] = ("unseen", [("gaussian_noise", {"var": (v, v)}, 1.0)])
for d in (-0.2, 0.2):
    G6[f"g6_bright{_tag(d)}"] = ("unseen", [("brightness", {"d": (d, d)}, 1.0)])
for d in (-0.3, 0.3):
    G6[f"g6_contrast{_tag(d)}"] = ("unseen", [("contrast", {"d": (d, d)}, 1.0)])
for c in (0.6, 1.5):
    G6[f"g6_sat{_tag(c)}"] = ("unseen", [("saturation", {"c": (c, c)}, 1.0)])
# Web zinciri: yükleme (küçültme + JPEG) ve yeniden paylaşım (ikinci JPEG)
G6["g6_web"] = ("mixed", [("rescale", {"f": (0.5, 0.9)}, 1.0), ("jpeg", {"q": (70, 90)}, 1.0),
                          ("jpeg", {"q": (60, 85)}, 1.0)])
for n in range(1, 6):
    G6[f"g6_chain{n}"] = ("mixed", [("chain", {"n": n}, 1.0)])

VIEWS.update({name: steps for name, (_, steps) in G6.items()})
SELECTION = ["g6_jpeg75", "g6_jpeg50", "g6_blur1", "g6_blur2"]   # augmentation seçimi: yalnızca görülen koşullar


def rng_of(seed, view, key):
    h = hashlib.md5(f"{seed}:{view}:{key}".encode()).hexdigest()[:16]
    return np.random.default_rng(int(h, 16))


def apply_view(img, view, key, seed):
    """Görünümün adımlarını görüntüye uygular. view: VIEWS anahtarı."""
    steps = VIEWS[view]
    if not steps:
        return img
    rng = rng_of(seed, POST.get(view, view), key)
    for name, param, p in steps:
        if rng.random() < p:
            img = OPS[name](img, rng, **param)
    return img


def chain_plan(view, key, seed):
    """Zincir görünümünde bu görüntüye uygulanan [(işlem, {parametre: değer})] (CSV kaydı için)."""
    (name, param, p), = VIEWS[view]
    assert name == "chain"
    rng = rng_of(seed, view, key)
    if rng.random() >= p:
        return []
    return [(op, {k: v[0] for k, v in prm.items()}) for op, prm in _plan(rng, param["n"])]


def patch_shuffle(img, rng, p=16, identity=False):
    """Yama karıştırma (jüri T1, §8.23): görüntü p × p karelere bölünür, kareler görüntü başına sabit tohumlu
    permütasyonla yer değiştirir; hiçbir kare yerinde kalmaz (derangement, reddetme örneklemesi).
    Kenarlar p'ye bölünmeli; 256 × 256'da 16'nın katları ViT'nin 16'lık ızgarasına hizalı.
    identity=True: aynı yol, özdeş permütasyon (boş karıştırma kontrolü).
    p liste ise kare boyu görüntü başına listeden eşit olasılıkla seçilir (§8.24, t1aug)."""
    if isinstance(p, list):
        p = p[int(rng.integers(len(p)))]
    x = np.asarray(img)
    h, w, c = x.shape
    if h % p or w % p:
        raise ValueError(f"{w}×{h} görüntü {p} px karelere bölünmüyor")
    gh, gw = h // p, w // p
    n = gh * gw
    perm = np.arange(n)
    while not identity and n > 1:
        perm = rng.permutation(n)
        if (perm != np.arange(n)).all():
            break
    tiles = x.reshape(gh, p, gw, p, c).transpose(0, 2, 1, 3, 4).reshape(n, p, p, c)
    y = tiles[perm].reshape(gh, gw, p, p, c).transpose(0, 2, 1, 3, 4).reshape(h, w, c)
    return Image.fromarray(np.ascontiguousarray(y))


OPS["patch_shuffle"] = patch_shuffle

# Jüri T1 (§8.23): model girdisinde (256 × 256, geometriden sonra). Her görünüm kendi adıyla çeker (POST[v] = v).
T1 = {f"t1_ps{p}": [("patch_shuffle", {"p": p}, 1.0)] for p in (128, 64, 32, 16)}
T1["t1_id"] = [("patch_shuffle", {"p": 16, "identity": True}, 1.0)]     # boş karıştırma (kontrol)
VIEWS.update(T1)
POST.update({v: v for v in T1})

# §8.24 ek deney: eğitim augmentation'ı. Kare boyu görüntü başına 32 ya da 64 px; 16 ve 128 eğitimde görülmez.
VIEWS["t1aug"] = [("patch_shuffle", {"p": [32, 64]}, 1.0)]
POST["t1aug"] = "t1aug"
