"""Realis'in web uygulaması ve REST API'si (belgesi: openapi.json).

  GET   /api/v1/health                  Model hazır mı?
  POST  /api/v1/analyses                Fotoğrafı inceler (gövde: dosyanın kendisi)
  POST  /api/v1/previews                Tarayıcının gösteremediği biçimler (HEIC) için JPEG önizleme
  GET   /api/v1/samples                 Örnek fotoğraflar
  GET   /api/v1/samples/{id}/image      Örneğin resmi
  POST  /api/v1/samples/{id}/analyses   Örneği inceler
  GET   /api/v1/score-distribution      Puan grafiğinin verisi

Durum bilgisi tutulmaz: Her istek tek başınadır, hiçbir fotoğraf ya da sonuç saklanmaz. Dosya form olarak değil, ham istek
gövdesi olarak gelir (büyük formlarda diske geçici dosya yazılır). Hatalar RFC 9457 biçimindedir: {title, status, code}.
"""
import json
import mimetypes
import threading
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_file
from werkzeug.exceptions import HTTPException

from realis import guvenlik
from realis.fotograf import AZAMI_BAYT, GirdiHatasi, oku, onizleme
from src.config import load_config
from src.explain.card import GOSTERGE, esik_yukle

KLASOR = Path(__file__).resolve().parent
KOK = "/api/v1"
HATALAR = {                                         # kod: (HTTP durumu, başlık)
    "bos": (400, "Empty file"), "istek": (400, "Bad request"), "yasak": (403, "Forbidden"),
    "buyuk": (413, "File too large"), "bicim": (415, "Unsupported image format"), "bozuk": (422, "Damaged image"),
    "piksel": (422, "Too many pixels"), "kucuk": (422, "Image too small"), "mesgul": (429, "Busy, try again soon"),
    "model": (503, "Model is not available"),
}
for uzanti, tur in ((".js", "text/javascript"), (".css", "text/css"), (".json", "application/json"),
                    (".svg", "image/svg+xml"), (".webmanifest", "application/manifest+json")):
    mimetypes.add_type(tur, uzanti)                 # Windows kayıt defteri bunları yanlış bildirebiliyor


class ModelYok(Exception):
    pass


class Model:
    """Analizi arka planda yükler; site model hazır olmadan da açılır."""

    def __init__(self, yukle):
        self._yukle, self._an, self.hata, self._bitti = yukle, None, None, threading.Event()
        threading.Thread(target=self._calis, daemon=True).start()

    def _calis(self):
        try:
            self._an = self._yukle()
        except Exception as e:                      # sayfada "model çalıştırılamadı", siyah pencerede ayrıntı
            self.hata = e
            print(f"Model açılamadı: {type(e).__name__}: {e}", flush=True)
        self._bitti.set()

    @property
    def hazir(self) -> bool:
        return self._an is not None

    def __call__(self, img, bicim):
        self._bitti.wait(300)
        if self._an is None:
            raise ModelYok
        return self._an(img, bicim)


def analiz_yukle():
    import torch

    from src.app.analyze import Analiz
    return Analiz("cuda" if torch.cuda.is_available() else "cpu")


def ornekleri_oku(yol: Path = KLASOR / "ornekler.json") -> list[dict]:
    """Yalnız dosyası bu bilgisayarda bulunan örnekler (veri seti görüntüleri repoya girmez)."""
    havuz = Path(load_config()["paths"]["genimage_pool"])
    o = [{**x, "dosya": havuz / x["path"]} for x in json.loads(yol.read_text(encoding="utf-8"))]
    return [x for x in o if x["dosya"].is_file()]


def hata(kod: str, durum: int | None = None) -> Response:
    d, baslik = HATALAR[kod]
    r = jsonify(type="about:blank", title=baslik, status=durum or d, code=kod)
    r.status_code, r.mimetype = durum or d, "application/problem+json"
    if kod == "mesgul":
        r.headers["Retry-After"] = "5"
    return r


def uygulama(yukle=analiz_yukle, ornekler: list[dict] | None = None, sira: guvenlik.Sira | None = None) -> Flask:
    app = Flask(__name__, static_folder="sayfa", static_url_path="/static")
    app.json.ensure_ascii = False
    app.config["MAX_CONTENT_LENGTH"] = AZAMI_BAYT + 1024
    guvenlik.kur(app)
    model, sira = Model(yukle), sira or guvenlik.Sira()
    ornek = {x["id"]: x for x in (ornekleri_oku() if ornekler is None else ornekler)}
    e = esik_yukle()
    dagilim = {**json.loads(GOSTERGE.read_text(encoding="utf-8")), "sinir": (e.a + e.b) / 2}

    # ---------- hatalar ----------
    app.register_error_handler(GirdiHatasi, lambda h: hata(h.kod))
    app.register_error_handler(guvenlik.Mesgul, lambda h: hata("mesgul"))
    app.register_error_handler(ModelYok, lambda h: hata("model"))

    @app.errorhandler(HTTPException)
    def http_hatasi(h):
        r = hata({413: "buyuk", 403: "yasak"}.get(h.code, "istek"), h.code)
        if getattr(h, "valid_methods", None):
            r.headers["Allow"] = ", ".join(h.valid_methods)
        return r

    @app.errorhandler(Exception)
    def genel_hata(h):
        print(f"Hata: {type(h).__name__}: {h}", flush=True)
        return hata("model", 500)

    # ---------- sayfa ----------
    @app.get("/")
    def sayfa():
        return app.send_static_file("index.html")

    # ---------- API ----------
    def incele(veri):
        with sira.gir():
            g = oku(veri())
            return jsonify(model(g.img, g.bicim))

    def govde():
        return request.get_data(cache=False)

    def ornek_bul(kimlik):
        return ornek[kimlik]["dosya"] if kimlik in ornek else abort(404)

    @app.get(f"{KOK}/health")
    def saglik():
        return jsonify(service="realis", ready=model.hazir, failed=model.hata is not None)

    @app.post(f"{KOK}/analyses")
    def analiz():
        return incele(govde)

    @app.post(f"{KOK}/previews")
    def onizle():
        with sira.gir():
            return Response(onizleme(oku(govde()).img), mimetype="image/jpeg")

    @app.get(f"{KOK}/samples")
    def ornek_listesi():
        return jsonify([{k: x[k] for k in ("id", "ad", "dogru")} for x in ornek.values()])

    @app.get(f"{KOK}/samples/<kimlik>/image")
    def ornek_resmi(kimlik):
        return send_file(ornek_bul(kimlik))

    @app.post(f"{KOK}/samples/<kimlik>/analyses")
    def ornek_analizi(kimlik):
        return incele(ornek_bul(kimlik).read_bytes)

    @app.get(f"{KOK}/score-distribution")
    def puan_dagilimi():
        return jsonify(dagilim)

    @app.get(f"{KOK}/openapi.json")
    def belge():
        return send_file(KLASOR / "openapi.json", mimetype="application/json")

    return app
