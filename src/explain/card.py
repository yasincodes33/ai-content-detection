"""Kanıt kartı, şablon açıklama metni ve puan göstergesi (§8.32). torch gerekmez.

Sitenin modeli G3-W2'dir (12 Aralık, kullanıcı kararıyla S2 sınavından önce; §8.43). s: G3-W2 skoru.
  s ≥ b → ai;  a < s < b → unsure (sınırda);  s ≤ a → real.  Olasılık σ(eğim · s + kesişim).
Sınırlar ve olasılık doğrusu results/g3w/zones_g3w2.json'dan (Reddit geliştirme kümesinde, sınavdan önce seçildi).
Eski kural (G3 + ikinci model G4, büyük görüntüye ayrı uyarı; §8.27–8.32) git geçmişinde.

Kart piksellerden gelen skoru, görüntünün boyutunu ve (sitede) dosyanın kendi kaynak bilgisini taşır; metin yalnız
karttan kurulur, bölge adı ve görsel ayrıntı (el, yüz, gölge …) hiç söylenmez: Katkı haritası geçerlilik testlerini
geçemedi (§8.28 KX1–2).

Kaynak bilgisi (src/explain/provenance.py, 12 Aralık): Dosyada yapay zekâ etiketi (ai, ai_edited) varsa karar "ai", neden
"provenance" olur; modelin kendi kararı model_decision'da kalır. Kamera imzası ve diğer durumlar kararı değiştirmez.
"""
import json
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np

from src.config import load_config
from src.explain.wording import explain, percent  # noqa: F401

ZONES_FILE = load_config()["paths"]["results"] / "g3w" / "zones_g3w2.json"
DISTRIBUTION_FILE = load_config()["paths"]["results"] / "card" / "score_distribution_g3w2.json"
NEAR_RANGE = (0.10, 0.90)   # yalnız metnin tonunu değiştirir, kararı değiştirmez
CROP_WARNING = 0.05         # görüntünün en az bu kadarı kırpıldıysa uyarılır

# Uyarı kodları (kartta durur; cümleler src/explain/wording.py'de):
#   OVERCONFIDENT        olasılık yeni üretken modellerde fazla emin olabilir (yüzde gösterilen her kartta; §8.27 K2)
#   NOT_ACCUSATION       kararsız sonuç suçlama değildir
#   SCOPE                yeni üretken modeller ve kısmi düzenleme
#   CROP                 yalnız merkez kare görüldü
#   ESTIMATE             sonuç tahmindir
#   PROVENANCE           karar dosyadaki yapay zekâ etiketinden geldi
WARNINGS = ("OVERCONFIDENT", "NOT_ACCUSATION", "SCOPE", "CROP", "PROVENANCE", "ESTIMATE")
PROVENANCE_DECIDES = ("ai", "ai_edited")


@dataclass(frozen=True)
class Thresholds:
    """a, b: kararsız bölgenin sınırları; olasılık σ(slope · s + intercept)."""
    a: float
    b: float
    slope: float
    intercept: float


def load_thresholds(path: Path = ZONES_FILE) -> Thresholds:
    z = json.loads(path.read_text(encoding="utf-8"))
    return Thresholds(a=z["lower"], b=z["upper"], slope=z["probability"]["slope"], intercept=z["probability"]["intercept"])


def probability(s: float, t: Thresholds) -> float:
    """Skor → yapay zekâ olasılığı σ(slope · s + intercept); skorla birlikte artar, bölge sınırları da bununla çevrilir."""
    return float(1 / (1 + np.exp(-(t.slope * s + t.intercept))))


def decide(s: float, t: Thresholds) -> tuple[str, str]:
    """(karar, neden); karar: "real" | "unsure" | "ai", neden: "model" | "boundary"."""
    if s >= t.b:
        return "ai", "model"
    if s > t.a:
        return "unsure", "boundary"
    return "real", "model"


def warning_codes(decision: str, unseen_share: float) -> list[str]:
    codes = ["OVERCONFIDENT"]
    if decision == "unsure":
        codes.append("NOT_ACCUSATION")
    if decision == "real":
        codes.append("SCOPE")
    if unseen_share >= CROP_WARNING:
        codes.append("CROP")
    return codes + ["ESTIMATE"]


def make_card(s: float, size: tuple[int, int], t: Thresholds, file_format: str | None = None) -> dict:
    """JSON'a yazılabilir kanıt kartı.

    s: G3-W2 skoru; size: (genişlik, yükseklik); file_format: yüklenen dosyanın biçimi (yalnız uyarı için, kararı
    etkilemez).
    """
    s, (w, h) = float(s), size
    decision, reason = decide(s, t)
    p = probability(s, t)
    unseen_share = 1 - min(w, h) / max(w, h)
    image = {"width": int(w), "height": int(h), "unseen_share": round(unseen_share, 4)}
    if file_format:
        image["format"] = file_format
    return {
        "version": 6,              # 4: "En yakın araç" kaldırıldı (§8.42); 5: G3-W2 (§8.43); 6: zones (§8.45)
        "model": "g3w2",
        "decision": decision,
        "reason": reason,
        "model_decision": decision,
        "score": round(s, 4),
        "p_ai": round(p, 6),
        "p_text": percent(p),
        "near_boundary": bool(NEAR_RANGE[0] < p < NEAR_RANGE[1]),
        # olasılık ölçeğindeki bölgeler: p < unsure_from gerçek, unsure_from ≤ p < ai_from kararsız, üstü yapay zekâ
        "zones": {"unsure_from": round(probability(t.a, t), 4), "ai_from": round(probability(t.b, t), 4)},
        "image": image,
        "warnings": warning_codes(decision, unseen_share),
        "provenance": None,
    }


def with_provenance(card: dict, provenance: dict) -> dict:
    """Karta dosyanın kaynak bilgisini ekler (yeni kart döner). Yapay zekâ etiketi kararı belirler."""
    card = {**card, "provenance": provenance}
    if provenance["kind"] in PROVENANCE_DECIDES:
        card |= {"decision": "ai", "reason": "provenance",
                 "warnings": [w for w in card["warnings"] if w != "ESTIMATE"] + ["PROVENANCE", "ESTIMATE"]}
    return card


# ---------- puan göstergesi ----------
COLORS = {
    "light": {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "line": "#c9c8c2", "real": "#2a78d6",
              "ai": "#eb6834", "neutral": "#898781"},
    "dark": {"surface": "#1a1a19", "ink": "#ffffff", "ink2": "#c3c2b7", "line": "#4a4a46", "real": "#3987e5",
             "ai": "#d95926", "neutral": "#898781"},
}


def density(s, x, bw):
    """Skorların x ızgarasında Gauss çekirdekli yoğunluğu (histogramla hızlı)."""
    dx = x[1] - x[0]
    s = np.asarray(s, np.float64)
    h = np.histogram(s, bins=np.r_[x - dx / 2, x[-1] + dx / 2])[0] / (len(s) * dx)
    t = np.arange(-int(4 * bw / dx), int(4 * bw / dx) + 1) * dx
    c = np.exp(-0.5 * (t / bw) ** 2)
    return np.convolve(h, c / c.sum(), mode="same")


def gauge_svg(card: dict, ref: dict, t: Thresholds, theme: str = "light") -> str:
    """Puan göstergesi (SVG metni): bilinen gerçek ve yapay zekâ görüntülerinin skor dağılımı, karar sınırı ve bu
    görüntü."""
    c = COLORS[theme]
    W, H, L, R, YT, YB = 680, 236, 20, 660, 66, 172
    x = np.asarray(ref["x"], float)
    x0, x1 = float(x[0]), float(x[-1])
    top = max(max(ref[n]) for n in ("real", "ai"))

    def px(v):
        return L + (min(max(v, x0), x1) - x0) / (x1 - x0) * (R - L)

    def py(v):
        return YB - v / top * (YB - YT)

    def path(n):
        return " L".join(f"{px(a):.1f},{py(b):.1f}" for a, b in zip(x, ref[n]))

    p = card["p_text"]
    title = {"ai": "Yapay zekâ", "real": "Gerçek", "unsure": "Kararsız"}[card["decision"]]
    color = {"ai": c["ai"], "real": c["real"], "unsure": c["neutral"]}[card["decision"]]
    mx, sx = px(card["score"]), px((t.a + t.b) / 2)
    tx = min(max(mx, L + 118), R - 118)
    halo = f'paint-order="stroke" stroke="{c["surface"]}" stroke-width="4" stroke-linejoin="round"'
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="100%" role="img" '
         f'aria-label="{escape(f"Puan göstergesi. Karar: {title}. Yapay zekâ olasılığı {p}.")}" '
         f'font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="13" style="background:{c["surface"]}">',
         f"<title>{escape(f'{title}: yapay zekâ olasılığı {p}')}</title>"]
    for n in ("real", "ai"):
        o.append(f'<path d="M{px(x0):.1f},{YB} L{path(n)} L{px(x1):.1f},{YB} Z" fill="{c[n]}" fill-opacity="0.16"/>')
        o.append(f'<path d="M{path(n)}" fill="none" stroke="{c[n]}" stroke-width="2" stroke-linejoin="round"/>')
    o += [f'<line x1="{L}" y1="{YB}" x2="{R}" y2="{YB}" stroke="{c["line"]}"/>',
          f'<line x1="{sx:.1f}" y1="{YT - 6}" x2="{sx:.1f}" y2="{YB + 5}" stroke="{c["ink2"]}" stroke-dasharray="2 3"/>',
          f'<text x="{sx:.1f}" y="{YB + 20}" text-anchor="middle" fill="{c["ink2"]}" font-size="12">Karar sınırı</text>',
          f'<text x="{L}" y="{YB + 20}" fill="{c["ink2"]}" font-size="12">← Gerçeğe benziyor</text>',
          f'<text x="{R}" y="{YB + 20}" text-anchor="end" fill="{c["ink2"]}" font-size="12">Yapay zekâya benziyor →</text>',
          f'<line x1="{mx:.1f}" y1="36" x2="{mx:.1f}" y2="{YB}" stroke="{c["ink"]}" stroke-width="2"/>',
          f'<circle cx="{mx:.1f}" cy="{YB}" r="7.5" fill="{color}" stroke="{c["surface"]}" stroke-width="2"/>',
          f'<text x="{tx:.1f}" y="24" text-anchor="middle" fill="{c["ink"]}" {halo}><tspan font-weight="600">Bu görüntü'
          f'</tspan> · yapay zekâ olasılığı {escape(p)}</text>']
    gx = L
    for n, name, width in (("real", "Bilinen gerçek fotoğraflar", 178), ("ai", "Bilinen yapay zekâ görüntüleri", 204)):
        o.append(f'<rect x="{gx}" y="{H - 21}" width="12" height="10" rx="2" fill="{c[n]}"/>')
        o.append(f'<text x="{gx + 18}" y="{H - 11}" fill="{c["ink2"]}" font-size="12">{name}</text>')
        gx += width + 18
    return "".join(o) + "</svg>"


def load_distribution(path: Path = DISTRIBUTION_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
