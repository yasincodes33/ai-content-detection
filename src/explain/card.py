"""Kanıt kartı, şablon açıklama metni ve puan göstergesi (§8.32). torch gerekmez.

Karar (§8.27 K1, §8.29 KARAR; t4 bütçesi 10 Aralık'ta %5'ten %2'ye alındı, §8.32): G3 skoru s, G4 puanı s4 = log P(sahte) − log P(gerçek).
  s ≥ b → sahte; a < s < b → emin değilim (sınırda); s ≤ a → gerçek, ama s4 ≥ t4 ise emin değilim (ikinci model şüpheli).
Olasılık σ(s / T). Kart yalnız piksellerden gelen skorları ve görüntünün boyutunu taşır; metin yalnız karttan kurulur,
bölge adı ve görsel ayrıntı (el, yüz, gölge …) hiç söylenmez: Katkı haritası geçerlilik testlerini geçemedi (§8.28 KX1–2).
"""
import json
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np

from src.config import ROOT

SINIF = ["gerçek", "midjourney", "sd14", "sd15", "wukong", "adm", "glide", "vqdm", "biggan"]     # G4 sınıf sırası
AILE = {"Midjourney": [1], "Stable Diffusion": [2, 3, 4], "ADM": [5], "GLIDE": [6], "VQDM": [7], "BigGAN": [8]}
BUYUK_KISA = 1024          # §8.31'in uygunluk şartı: OpenFake gerçekleri kısa kenar ≥ 1.024
G4_BUTCE = "0.02"          # ikinci model: val_sel gerçeklerinin %2'si (t4 −1,1401, P(sahte) ≥ 0,242; §8.32 KARAR)
YAKIN = (0.10, 0.90)       # yalnız metnin tonunu değiştirir, kararı değiştirmez
GOSTERGE = ROOT / "results" / "kart" / "gosterge.json"

UYARI = {
    "K2": "Bu yüzde eğitimde görülen üreticilere göre; yeni üreticilerde fazla emin olabilir.",
    "BUYUK": "Büyük fotoğraflarda sık yanılıyorum: Denediğim 600 gerçek fotoğrafın yaklaşık üçte birine yanlışlıkla "
             "\"sahte\" dedim.",
    "BUYUK_KARARSIZ": "Büyük fotoğraflarda sık kararsız kalıyorum: Denediğim 600 gerçek fotoğrafın yaklaşık dörtte "
                      "birinde emin olamadım.",
    "SUCLAMA_DEGIL": "Bu bir suçlama değildir.",
    "SUPHE_ORANI": "İkinci model gerçek fotoğraflardan da bazen şüphelenir (bilinen gerçeklerin yaklaşık ellide birinde).",
    "KAPSAM": "Yeni üretken modellerin görüntülerini kaçırabilirim; kısmi düzenleme hakkında bir şey söylemem.",
    "KIRPMA": "Yalnız ortadaki kare bölüme baktım; kenarlarda kalan kısmı (yaklaşık %{pay}) görmedim.",
    "OLASILIK": "Bu bir olasılık tahminidir, kanıt değildir.",
}


@dataclass(frozen=True)
class Esik:
    T: float
    a: float
    b: float
    t4: float


def esik_yukle(root: Path = ROOT) -> Esik:
    g = json.loads((root / "results" / "g7" / "calibrators.json").read_text(encoding="utf-8"))["g3"]
    z = json.loads((root / "results" / "g7b" / "thresholds.json").read_text(encoding="utf-8"))
    a, b = g["zones"]["0.01"]["a"], g["zones"]["0.01"]["b"]
    if (z["a"], z["b"]) != (a, b):
        raise ValueError("G7 ve G7-B bölge sınırları farklı")
    return Esik(T=g["T"], a=a, b=b, t4=z["G"][G4_BUTCE]["t4"])


def s4_of(L):
    """G4 lojitleri [..., 9] → s4 = logsumexp(sahte sınıflar) − gerçek."""
    L = np.asarray(L, np.float64)
    m = L[..., 1:].max(-1, keepdims=True)
    return m[..., 0] + np.log(np.exp(L[..., 1:] - m).sum(-1)) - L[..., 0]


def karar_ver(s: float, s4: float, e: Esik) -> tuple[str, str]:
    """(karar, neden); neden: "g3" | "sinir" | "g4"."""
    if s >= e.b:
        return "sahte", "g3"
    if s > e.a:
        return "emin değilim", "sinir"
    return ("emin değilim", "g4") if s4 >= e.t4 else ("gerçek", "g3")


def yuzde(p: float) -> str:
    if p >= 0.99:
        return "%99'un üzerinde"
    if p < 0.01:
        return "%1'in altında"
    return f"%{round(100 * p)}"


def kart_yap(s: float, L4, boyut: tuple[int, int], e: Esik) -> dict:
    """s: G3 skoru; L4: G4 lojitleri [9]; boyut: (genişlik, yükseklik) → JSON'a yazılabilir kanıt kartı."""
    L4 = np.asarray(L4, np.float64)
    s, s4, (w, h) = float(s), float(s4_of(L4)), boyut
    karar, neden = karar_ver(s, s4, e)
    p = float(1 / (1 + np.exp(-s / e.T)))
    kisa, gorulmeyen = min(w, h), 1 - min(w, h) / max(w, h)
    k = {"surum": 1, "karar": karar, "neden": neden, "skor": round(s, 4), "p_sahte": round(p, 6), "p_metin": yuzde(p),
         "sinira_yakin": bool(YAKIN[0] < p < YAKIN[1]), "g4": {"s4": round(s4, 4)}, "aile": None,
         "goruntu": {"genislik": int(w), "yukseklik": int(h), "gorulmeyen_pay": round(gorulmeyen, 4),
                     "buyuk": bool(kisa >= BUYUK_KISA)}}
    if karar == "sahte":
        q = np.exp(L4[1:] - L4[1:].max())
        q /= q.sum()
        ad = max(AILE, key=lambda n: q[[i - 1 for i in AILE[n]]].sum())
        k["aile"] = {"ad": ad, "pay": round(float(q[[i - 1 for i in AILE[ad]]].sum()), 4)}
    u = ["K2"]                                                      # yüzde gösterilen her kartta (§8.27 K2)
    if karar == "sahte" and k["goruntu"]["buyuk"]:
        u.append("BUYUK")
    if karar == "emin değilim":
        u.append("SUCLAMA_DEGIL")
        if k["goruntu"]["buyuk"]:
            u.append("BUYUK_KARARSIZ")
        elif neden == "g4":
            u.append("SUPHE_ORANI")
    if karar == "gerçek":
        u.append("KAPSAM")
    if gorulmeyen >= 0.05:
        u.append("KIRPMA")
    k["uyarilar"] = u + ["OLASILIK"]
    return k


def metin(k: dict) -> dict:
    """Kart → {"baslik", "govde": [cümle], "uyarilar": [cümle]}. Yalnız karttaki bilgi; hiçbir şey uydurulmaz."""
    yakin = k["sinira_yakin"]
    if k["karar"] == "sahte":
        bas = "Sahte"
        g = ["Bu görüntü yapay zekâ ile üretilmiş olabilir, ama puan karar sınırına yakın." if yakin
             else "Bu görüntü büyük olasılıkla yapay zekâ ile üretilmiş."]
        g.append(f"Sahte olasılığı {k['p_metin']}.")
        g.append(f"Tanıdığım üretken modeller içinde en yakını: {k['aile']['ad']}. Bu yalnız bir tahmin; tanımadığım bir "
                 "model de olabilir.")
    elif k["karar"] == "gerçek":
        bas = "Gerçek"
        g = ["Belirgin bir yapay zekâ izi bulamadım, ama puan karar sınırına yakın." if yakin
             else "Yapay zekâ izi bulamadım.", f"Sahte olasılığı {k['p_metin']}."]
    else:
        bas = "Emin değilim"
        g = ["Ana model gerçek diyor ama ikinci model şüpheli bir iz buldu." if k["neden"] == "g4"
             else "Puan karar sınırının tam üzerinde; iki yönde de yeterince güçlü bir iz yok."]
        g.append(f"Ana modele göre sahte olasılığı {k['p_metin']}.")
    pay = round(100 * k["goruntu"]["gorulmeyen_pay"])
    return {"baslik": bas, "govde": g, "uyarilar": [UYARI[u].replace("{pay}", str(pay)) for u in k["uyarilar"]]}


# ---------- puan göstergesi ----------
RENK = {"acik": {"zemin": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "cizgi": "#c9c8c2", "gercek": "#2a78d6",
                 "sahte": "#eb6834", "notr": "#898781"},
        "koyu": {"zemin": "#1a1a19", "ink": "#ffffff", "ink2": "#c3c2b7", "cizgi": "#4a4a46", "gercek": "#3987e5",
                 "sahte": "#d95926", "notr": "#898781"}}


def yogunluk(s, x, bw):
    """Skorların x ızgarasında Gauss çekirdekli yoğunluğu (histogramla hızlı)."""
    dx = x[1] - x[0]
    s = np.asarray(s, np.float64)
    h = np.histogram(s, bins=np.r_[x - dx / 2, x[-1] + dx / 2])[0] / (len(s) * dx)
    t = np.arange(-int(4 * bw / dx), int(4 * bw / dx) + 1) * dx
    c = np.exp(-0.5 * (t / bw) ** 2)
    return np.convolve(h, c / c.sum(), mode="same")


def gosterge_svg(k: dict, ref: dict, e: Esik, tema: str = "acik") -> str:
    """Puan göstergesi (SVG metni): bilinen gerçek ve sahte görüntülerin G3 skor dağılımı, karar sınırı ve bu görüntü.

    Büyük görüntüde (kısa kenar ≥ 1.024) internetten büyük gerçek fotoğrafların dağılımı da çizilir: bu fotoğrafların
    puanı eğitimdekilerden yüksek, gösterge bunu saklarsa fazla emin görünür.
    """
    c = RENK[tema]
    W, H, L, R, YT, YB = 680, 236, 20, 660, 66, 172
    x = np.asarray(ref["x"], float)
    x0, x1 = float(x[0]), float(x[-1])
    buyuk = k["goruntu"]["buyuk"]
    seri = ["gercek", "sahte"] + (["buyuk_gercek"] if buyuk else [])
    ust = max(max(ref[n]) for n in ("gercek", "sahte", "buyuk_gercek"))

    def px(v):
        return L + (min(max(v, x0), x1) - x0) / (x1 - x0) * (R - L)

    def py(v):
        return YB - v / ust * (YB - YT)

    def yol(n):
        return " L".join(f"{px(a):.1f},{py(b):.1f}" for a, b in zip(x, ref[n]))

    p = k["p_metin"]
    bas = {"sahte": "Sahte", "gerçek": "Gerçek", "emin değilim": "Emin değilim"}[k["karar"]]
    renk = {"sahte": c["sahte"], "gerçek": c["gercek"], "emin değilim": c["notr"]}[k["karar"]]
    mx, sx = px(k["skor"]), px((e.a + e.b) / 2)
    tx = min(max(mx, L + 118), R - 118)
    halo = f'paint-order="stroke" stroke="{c["zemin"]}" stroke-width="4" stroke-linejoin="round"'
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="100%" role="img" '
         f'aria-label="{escape(f"Puan göstergesi. Karar: {bas}. Sahte olasılığı {p}.")}" '
         f'font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="13" style="background:{c["zemin"]}">',
         f"<title>{escape(f'{bas}: sahte olasılığı {p}')}</title>"]
    for n in seri[:2]:
        o.append(f'<path d="M{px(x0):.1f},{YB} L{yol(n)} L{px(x1):.1f},{YB} Z" fill="{c[n]}" fill-opacity="0.16"/>')
        o.append(f'<path d="M{yol(n)}" fill="none" stroke="{c[n]}" stroke-width="2" stroke-linejoin="round"/>')
    if buyuk:
        o.append(f'<path d="M{yol("buyuk_gercek")}" fill="none" stroke="{c["ink2"]}" stroke-width="1.6" '
                 'stroke-dasharray="5 4" stroke-linejoin="round"/>')
    o += [f'<line x1="{L}" y1="{YB}" x2="{R}" y2="{YB}" stroke="{c["cizgi"]}"/>',
          f'<line x1="{sx:.1f}" y1="{YT - 6}" x2="{sx:.1f}" y2="{YB + 5}" stroke="{c["ink2"]}" stroke-dasharray="2 3"/>',
          f'<text x="{sx:.1f}" y="{YB + 20}" text-anchor="middle" fill="{c["ink2"]}" font-size="12">Karar sınırı</text>',
          f'<text x="{L}" y="{YB + 20}" fill="{c["ink2"]}" font-size="12">← Gerçeğe benziyor</text>',
          f'<text x="{R}" y="{YB + 20}" text-anchor="end" fill="{c["ink2"]}" font-size="12">Yapay zekâya benziyor →</text>',
          f'<line x1="{mx:.1f}" y1="36" x2="{mx:.1f}" y2="{YB}" stroke="{c["ink"]}" stroke-width="2"/>',
          f'<circle cx="{mx:.1f}" cy="{YB}" r="7.5" fill="{renk}" stroke="{c["zemin"]}" stroke-width="2"/>',
          f'<text x="{tx:.1f}" y="24" text-anchor="middle" fill="{c["ink"]}" {halo}><tspan font-weight="600">Bu görüntü'
          f'</tspan> · sahte olasılığı {escape(p)}</text>']
    gx = L
    for n, ad, gen in (("gercek", "Bilinen gerçek fotoğraflar", 178), ("sahte", "Bilinen yapay zekâ görüntüleri", 204),
                       ("buyuk_gercek", "İnternetten büyük gerçek fotoğraflar", 0)):
        if n not in seri:
            continue
        if n == "buyuk_gercek":
            o.append(f'<line x1="{gx}" y1="{H - 16}" x2="{gx + 18}" y2="{H - 16}" stroke="{c["ink2"]}" stroke-width="1.6" '
                     'stroke-dasharray="5 4"/>')
        else:
            o.append(f'<rect x="{gx}" y="{H - 21}" width="12" height="10" rx="2" fill="{c[n]}"/>')
        o.append(f'<text x="{gx + (24 if n == "buyuk_gercek" else 18)}" y="{H - 11}" fill="{c["ink2"]}" font-size="12">{ad}</text>')
        gx += gen + 18
    return "".join(o) + "</svg>"


def gosterge_yukle(yol: Path = GOSTERGE) -> dict:
    return json.loads(yol.read_text(encoding="utf-8"))
