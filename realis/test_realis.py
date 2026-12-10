"""Site testleri (§8.33): iki dil, dosya hazırlama, sunucu. torch, model ve veri seti gerekmez."""
import io
import json
import re
import threading
import time
import urllib.request

import numpy as np
import pytest
from PIL import Image

from realis.api import HATALAR, KLASOR, KOK, uygulama
from realis.fotograf import AZAMI_BAYT, GirdiHatasi, oku, onizleme
from realis.guvenlik import Sira
from src.explain.anlatim import ORAN, SOZ, metin, yuzde
from src.explain.card import esik_yukle, kart_yap

STATIK = KLASOR / "sayfa"
GERCEK, SUPHE = np.r_[9.0, np.zeros(8)], np.r_[0.0, 5, np.zeros(7)]


def resim(w=300, h=200, mode="RGB", fmt="JPEG", **k):
    rng = np.random.default_rng(0)
    a = {"RGB": (h, w, 3), "RGBA": (h, w, 4), "L": (h, w)}[mode]
    b = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, a, dtype=np.uint8), mode).save(b, fmt, **k)
    return b.getvalue()


def sayilar(s):
    return sorted(re.findall(r"\d+", s.replace("16 × 16", "").replace("256,000", "256").replace("256 bin", "256")))


def yapi(x):
    """Metinleri atıp yalnız iskeleti ve metinlerdeki sayıları bırakır."""
    if isinstance(x, dict):
        return {k: yapi(v) for k, v in x.items()}
    if isinstance(x, list):
        return [yapi(v) for v in x]
    return sayilar(x) if isinstance(x, str) else x


def kartlar():
    e = esik_yukle()
    for s in (-9.0, -0.5, 0.42, 1.0, 9.0):
        for L4 in (GERCEK, SUPHE):
            for wh in ((300, 300), (500, 375), (4000, 3000)):
                for bicim in (None, "JPEG", "PNG", "WebP", "HEIC"):
                    yield kart_yap(s, L4, wh, e, bicim)


def test_sayfa_metinleri_iki_dilde_ayni():
    t = json.loads((STATIK / "metin.json").read_text(encoding="utf-8"))
    assert list(t) == ["tr", "en"]
    # "bin" / "2,7 milyon" gibi yazım farkları dışında iki dilin iskeleti ve sayıları aynı
    tr, en = yapi(t["tr"]), yapi(t["en"])
    assert tr == en
    for d in ("tr", "en"):
        assert t[d]["bas"] == [SOZ[d]["bas"][k] for k in ("gerçek", "emin değilim", "sahte")]
        tum = json.dumps(t[d], ensure_ascii=False)
        assert "{ad}" not in tum and "sahte " not in tum.lower().replace("sahte bir parça", "")
        assert not re.search(r"\b(bulamadım|değilim|kaldım|yanılıyorum)\b", tum)


def test_sayfanin_kullandigi_anahtarlar_var():
    t = json.loads((STATIK / "metin.json").read_text(encoding="utf-8"))
    js, html = (STATIK / "site.js").read_text(encoding="utf-8"), (STATIK / "index.html").read_text(encoding="utf-8")
    for k in set(re.findall(r"\bL\.(\w+)", js)) | set(re.findall(r'data-t="(\w+)"', html)):
        assert k in t["tr"], k
    kimlik = set(re.findall(r'id="(\w+)"', html))
    assert set(re.findall(r"\$\('(\w+)'\)", js)) <= kimlik
    assert "http://" not in html + js and "https://" not in html + js           # dış kaynak yok (çevrimdışı çalışır)
    assert "style=" not in html and not re.search(r'style="[^…]', js)           # sıkı CSP: satır içi stil yok
    assert "<script>" not in html and not re.search(r"\son\w+=", html)          # satır içi kod yok
    assert set(HATALAR) <= set(t["tr"]["hata"]) and set(HATALAR) <= set(t["en"]["hata"])    # her hatanın cümlesi var


def test_sonuc_metinleri():
    n, bas = 0, set()
    for k in kartlar():
        tr, en = metin(k), metin(k, "en")
        assert yapi(tr) == yapi(en), (tr, en)
        assert [len(tr[a]) for a in ("govde", "uyarilar")] == [2, 1]
        tum = json.dumps(tr, ensure_ascii=False)
        assert "{" not in tr["govde"][1] and yuzde(k["p_sahte"]) in tum and yuzde(k["p_sahte"], "en") in str(en)
        assert not re.search(r"\b\w+(adım|edim|ıyorum|iyorum)\b|[Ss]ahte|kesinlikle", tum)
        if tr["nokta"]:
            assert str(tr["nokta"]) in tr["govde"][1]
        assert (tr["nokta"] is None) == (k["karar"] == "emin değilim")
        assert ("WebP" in tum) == (k["goruntu"].get("bicim") == "WebP")
        bas.add(tr["baslik"])
        if k["karar"] == "sahte" and k["goruntu"]["buyuk"]:
            assert tr["baslik"] == "Yapay zekâ olabilir"
        n += 1
    assert n == 150 and bas == {"Büyük olasılıkla gerçek", "Gerçek olabilir", "Model kararsız kaldı", "Yapay zekâ olabilir",
                                "Büyük olasılıkla yapay zekâ"}
    for ad, v in ORAN.items():
        assert all(str(v) in SOZ[d]["guven"][ad] for d in SOZ)


@pytest.mark.parametrize("fmt,k,bicim", [("JPEG", {}, "JPEG"), ("PNG", {}, "PNG"), ("WEBP", {"lossless": True}, "WebP"),
                                         ("HEIF", {"quality": 80}, "HEIC"), ("MPO", {}, "JPEG")])
def test_girdi_bicimleri(fmt, k, bicim):
    g = oku(resim(fmt=fmt, **k))
    assert (g.img.mode, g.img.size, g.bicim, g.dondu) == ("RGB", (300, 200), bicim, False)


def test_girdi_hatalari():
    def kod(b):
        with pytest.raises(GirdiHatasi) as h:
            oku(b)
        return h.value.kod
    assert kod(b"") == "bos" and kod(b"\0" * (AZAMI_BAYT + 1)) == "buyuk" and kod(b"merhaba dunya") == "bicim"
    assert kod(resim(fmt="GIF")) == "bicim" and kod(resim(100, 300)) == "kucuk"
    assert kod(resim()[:2000]) == "bozuk" and kod(resim(fmt="PNG")[:3000]) == "bozuk"
    b = io.BytesIO()
    Image.new("1", (12_000, 11_000)).save(b, "PNG")             # küçük dosya, 132 milyon piksel
    assert kod(b.getvalue()) == "piksel"
    b = io.BytesIO()
    Image.new("1", (30_000, 30_000)).save(b, "PNG")             # açma bombası
    assert kod(b.getvalue()) == "piksel"


def test_girdi_yon():
    """EXIF yönü 6 olan (yan çekilmiş) fotoğraf düz okunur; HEIC'te iki kez çevrilmez."""
    im = Image.new("RGB", (300, 200), "blue")
    im.paste("red", (0, 0, 150, 200))                           # sol yarı kırmızı
    for fmt in ("JPEG", "HEIF"):
        for yonu, boyut, kirmizi in ((1, (300, 200), (30, 100)), (6, (200, 300), (100, 30)), (3, (300, 200), (270, 100)),
                                     (8, (200, 300), (100, 270))):
            ex = Image.Exif()
            ex[0x0112] = yonu
            b = io.BytesIO()
            im.save(b, fmt, exif=ex.tobytes(), quality=95)
            g = oku(b.getvalue())
            assert g.img.size == boyut and g.img.getpixel(kirmizi)[0] > 180, (fmt, yonu, g.img.size)
            assert g.img.getpixel((boyut[0] - 1 - kirmizi[0], boyut[1] - 1 - kirmizi[1]))[2] > 180
    ex = Image.Exif()
    ex[0x0112] = 6
    b = io.BytesIO()
    im.save(b, "JPEG", exif=ex)
    assert oku(b.getvalue()).dondu and not oku(b.getvalue(), yon=False).dondu


def test_girdi_renk_turleri():
    for mode, fmt in (("L", "JPEG"), ("RGBA", "PNG")):
        assert oku(resim(mode=mode, fmt=fmt)).img.mode == "RGB"
    b = io.BytesIO()
    Image.fromarray(np.full((200, 300), 32_768, np.uint16)).save(b, "PNG")      # 16 bit gri
    assert abs(oku(b.getvalue()).img.getpixel((5, 5))[0] - 128) <= 1
    b = io.BytesIO()
    Image.new("CMYK", (300, 200)).save(b, "JPEG")
    assert oku(b.getvalue()).img.mode == "RGB"


def test_onizleme():
    with Image.open(io.BytesIO(onizleme(Image.new("RGB", (4000, 3000))))) as im:
        assert im.format == "JPEG" and max(im.size) == 1600


# ---------- sunucu ----------
def sahte_analiz():
    e = esik_yukle()

    def an(img, bicim):
        k = kart_yap(-9.0, GERCEK, img.size, e, bicim)
        return {"kart": k, "metin": metin(k), "metin_en": metin(k, "en")}
    return an


@pytest.fixture
def ornek(tmp_path):
    (tmp_path / "o.jpg").write_bytes(resim())
    return [{"id": "deneme", "ad": {"tr": "a", "en": "b"}, "dogru": "gerçek", "dosya": tmp_path / "o.jpg"}]


@pytest.fixture
def ist(ornek):
    return uygulama(sahte_analiz, ornek).test_client()


BAS = {"X-Realis": "1", "Content-Type": "application/octet-stream"}


def sorun(r, durum, kod):
    """Yanıt, RFC 9457 biçiminde beklenen hata mı?"""
    assert r.mimetype == "application/problem+json" and r.json["status"] == r.status_code, r.data
    return (r.status_code, r.json["code"]) == (durum, kod)


def test_sayfa_ve_dosyalar(ist):
    r = ist.get("/")
    assert r.status_code == 200 and "Realis" in r.text
    for y, tur in (("site.css", "text/css"), ("site.js", "text/javascript"), ("tema.js", "text/javascript"),
                   ("metin.json", "application/json"), ("logo.svg", "image/svg+xml"), ("simge-512.png", "image/png"),
                   ("manifest.webmanifest", "application/manifest+json")):
        r = ist.get("/static/" + y)
        assert r.status_code == 200 and r.mimetype == tur, (y, r.mimetype)
    m = json.loads((STATIK / "manifest.webmanifest").read_text(encoding="utf-8"))
    assert all(ist.get(i["src"]).status_code == 200 for i in m["icons"])


def test_guvenlik_basliklari(ist):
    for yol in ("/", "/static/site.js", KOK + "/health", "/olmayan"):
        b = ist.get(yol).headers
        assert "unsafe" not in b["Content-Security-Policy"] and "default-src 'none'" in b["Content-Security-Policy"]
        assert b["X-Frame-Options"] == "DENY" and b["X-Content-Type-Options"] == "nosniff"
        assert "camera=()" in b["Permissions-Policy"] and b["Referrer-Policy"] == "no-referrer"
        assert "Set-Cookie" not in b and "Access-Control-Allow-Origin" not in b


def test_yalniz_bu_bilgisayar(ist):
    assert sorun(ist.get("/", headers={"Host": "kotu.example"}), 403, "yasak")
    assert ist.get("/", headers={"Host": "127.0.0.1:8765"}).status_code == 200
    assert sorun(ist.post(KOK + "/analyses", data=resim()), 403, "yasak")                # başka bir sitenin formu
    for s, durum in (("cross-site", 403), ("same-site", 403), ("same-origin", 200), ("none", 200)):
        assert ist.get(KOK + "/samples", headers={"Sec-Fetch-Site": s}).status_code == durum
    assert ist.get("/", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 200      # bağlantıya tıklayıp gelmek serbest


@pytest.mark.parametrize("yol", ["/static/../api.py", "/static/..%2fapi.py", "/static/%2e%2e/%2e%2e/README.md", "/.git/config",
                                 "/static/CON", "/static/NUL.txt", "/static/site.css::$DATA", "/static/..%5capi.py", "/api.py", KOK + "/samples/..%2f..%2fapi.py/image"])
def test_baska_dosyalar_sizmaz(ist, yol):
    assert ist.get(yol).status_code == 404


def test_api_ornekler(ist):
    g = ist.get(KOK + "/score-distribution").json
    assert len(g["x"]) == len(g["gercek"]) == len(g["sahte"]) == len(g["buyuk_gercek"]) and abs(g["sinir"] - 0.425) < 0.01
    o = ist.get(KOK + "/samples").json
    assert o == [{"id": "deneme", "ad": {"tr": "a", "en": "b"}, "dogru": "gerçek"}]         # dosya yolu sızmaz
    assert ist.get(KOK + "/samples/deneme/image").data == resim()
    assert ist.post(KOK + "/samples/deneme/analyses", headers=BAS).json["kart"]["karar"] == "gerçek"
    assert sorun(ist.get(KOK + "/samples/yok/image"), 404, "istek")
    assert sorun(ist.post(KOK + "/samples/yok/analyses", headers=BAS), 404, "istek")


def test_api_analiz(ist):
    r = ist.post(KOK + "/analyses", data=resim(fmt="WEBP"), headers=BAS)
    assert r.status_code == 200 and r.json["kart"]["karar"] == "gerçek" and r.json["kart"]["goruntu"]["bicim"] == "WebP"
    assert r.headers["Cache-Control"] == "no-store"
    for veri, durum, kod in ((b"merhaba", 415, "bicim"), (b"", 400, "bos"), (resim()[:2000], 422, "bozuk"),
                             (resim(90, 90), 422, "kucuk"), (b"\0" * (AZAMI_BAYT + 2000), 413, "buyuk")):
        assert sorun(ist.post(KOK + "/analyses", data=veri, headers=BAS), durum, kod)
    r = ist.get(KOK + "/analyses")
    assert sorun(r, 405, "istek") and "POST" in r.headers["Allow"]
    assert ist.post(KOK + "/previews", data=resim(fmt="HEIF"), headers=BAS).data[:2] == b"\xff\xd8"


def test_api_belgesi(ist):
    """openapi.json, sunucudaki bütün adresleri ve yalnız onları anlatır."""
    belge = {(y.replace("{id}", "<kimlik>"), m.upper()) for y, x in ist.get(KOK + "/openapi.json").json["paths"].items() for m in x}
    gercek = {(r.rule, m) for r in ist.application.url_map.iter_rules() if r.rule.startswith("/api/")
              for m in r.methods - {"HEAD", "OPTIONS"}}
    assert belge == gercek


def test_model_acilamazsa():
    def patla():
        raise RuntimeError("ağırlık yok")
    c = uygulama(patla, []).test_client()
    r = c.post(KOK + "/analyses", data=resim(), headers=BAS)
    assert sorun(r, 503, "model") and "ağırlık" not in r.text                             # iç ayrıntı sızmaz
    assert c.get(KOK + "/health").json == {"service": "realis", "ready": False, "failed": True}


def test_beklenmeyen_hata_ayrinti_sizdirmaz(ornek):
    def yukle():
        def an(img, bicim):
            raise ValueError("gizli yol D:/")
        return an
    r = uygulama(yukle, ornek).test_client().post(KOK + "/analyses", data=resim(), headers=BAS)
    assert sorun(r, 500, "model") and "gizli" not in r.text


def test_analiz_sirasi(ornek):
    """Aynı anda tek fotoğraf işlenir; sıra dolunca 429 döner, sonra yeniden kabul edilir."""
    basla, devam, ayni, tepe = threading.Event(), threading.Event(), [0], [0]
    ic = sahte_analiz()

    def yukle():
        def an(img, bicim):
            ayni[0] += 1
            tepe[0] = max(tepe[0], ayni[0])
            basla.set()
            devam.wait(10)
            ayni[0] -= 1
            return ic(img, bicim)
        return an
    sira = Sira(3)
    app = uygulama(yukle, ornek, sira)
    sonuc = []

    def yolla():
        sonuc.append(app.test_client().post(KOK + "/analyses", data=resim(), headers=BAS).status_code)
    T = [threading.Thread(target=yolla, daemon=True) for _ in range(3)]
    for x in T:
        x.start()
    assert basla.wait(10)
    son = time.monotonic() + 10
    while sira._yer._value and time.monotonic() < son:         # üç istek de sıraya girene kadar
        time.sleep(0.01)
    assert sira._yer._value == 0
    r = app.test_client().post(KOK + "/analyses", data=resim(), headers=BAS)
    assert sorun(r, 429, "mesgul") and r.headers["Retry-After"] == "5"
    devam.set()
    for x in T:
        x.join()
    assert sonuc == [200] * 3 and tepe[0] == 1
    assert app.test_client().post(KOK + "/analyses", data=resim(), headers=BAS).status_code == 200


def test_yuklenen_dosya_diske_yazilmaz(ornek, monkeypatch):
    """Gerçek sunucuyla büyük dosya: waitress geçici dosya açmamalı."""
    sunucu = pytest.importorskip("realis.sunucu", reason="waitress yalnız sitenin ortamında")
    import waitress.buffers

    def yasak(*a, **k):
        raise AssertionError("diske yazıldı")
    monkeypatch.setattr(waitress.buffers.TempfileBasedBuffer, "__init__", yasak)
    kapi = sunucu.bos_kapi(18765)
    s = sunucu.sunucu_kur(uygulama(sahte_analiz, ornek), kapi)
    threading.Thread(target=s.run, daemon=True).start()
    veri = resim(2400, 2400, fmt="PNG")
    assert 15_000_000 < len(veri) < AZAMI_BAYT
    r = urllib.request.Request(f"http://127.0.0.1:{kapi}{KOK}/analyses", data=veri, headers=BAS)
    with urllib.request.urlopen(r, timeout=30) as y:
        assert json.load(y)["kart"]["karar"] == "gerçek" and "Server" not in y.headers
    s.close()
