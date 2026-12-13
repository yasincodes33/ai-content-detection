"""Realis'in web uygulaması ve REST API'si (belgesi: openapi.json).

  GET   /api/v1/health                  Model hazır mı?
  POST  /api/v1/analyses                Fotoğrafı inceler (gövde: dosyanın kendisi)
  POST  /api/v1/previews                Tarayıcının gösteremediği biçimler (HEIC) için JPEG önizleme
  GET   /api/v1/samples                 Örnek fotoğraflar
  GET   /api/v1/samples/{id}/image      Örneğin resmi
  POST  /api/v1/samples/{id}/analyses   Örneği inceler

Durum bilgisi tutulmaz: Her istek tek başınadır, hiçbir fotoğraf ya da sonuç saklanmaz. Dosya form olarak değil, ham istek
gövdesi olarak gelir (büyük formlarda diske geçici dosya yazılır). Hatalar RFC 9457 biçimindedir: {title, status, code}.
"""
import json
import mimetypes
import threading
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_file
from werkzeug.exceptions import HTTPException

from realis import security
from realis.photo import MAX_BYTES, InputError, make_preview, read_photo
from src.config import load_config
from src.explain.card import with_provenance
from src.explain.provenance import read_provenance
from src.explain.wording import explain

HERE = Path(__file__).resolve().parent
API_ROOT = "/api/v1"
MODEL_TIMEOUT = 300                                 # saniye; ilk açılışta model yüklenene kadar beklenir
ERRORS = {                                          # kod: (HTTP durumu, başlık)
    "empty": (400, "Empty file"),
    "bad_request": (400, "Bad request"),
    "forbidden": (403, "Forbidden"),
    "too_large": (413, "File too large"),
    "unsupported_format": (415, "Unsupported image format"),
    "damaged": (422, "Damaged image"),
    "too_many_pixels": (422, "Too many pixels"),
    "too_small": (422, "Image too small"),
    "busy": (429, "Busy, try again soon"),
    "model": (503, "Model is not available"),
}
for suffix, mime in ((".js", "text/javascript"), (".css", "text/css"), (".json", "application/json"),
                     (".svg", "image/svg+xml"), (".webmanifest", "application/manifest+json")):
    mimetypes.add_type(mime, suffix)                # Windows kayıt defteri bunları yanlış bildirebiliyor


class ModelUnavailable(Exception):
    pass


class Model:
    """Modeli arka planda yükler; site model hazır olmadan da açılır."""

    def __init__(self, load):
        self._load, self._analyze, self.error, self._done = load, None, None, threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            self._analyze = self._load()
        except Exception as e:                      # sayfada "model çalıştırılamadı", siyah pencerede ayrıntı
            self.error = e
            print(f"Model açılamadı: {type(e).__name__}: {e}", flush=True)
        self._done.set()

    @property
    def ready(self) -> bool:
        return self._analyze is not None

    def __call__(self, img, file_format):
        self._done.wait(MODEL_TIMEOUT)
        if self._analyze is None:
            raise ModelUnavailable
        return self._analyze(img, file_format)


def load_analyzer():
    import torch

    from src.app.analyze import Analyzer
    return Analyzer("cuda" if torch.cuda.is_available() else "cpu")


def load_samples(path: Path = HERE / "samples.json") -> list[dict]:
    """Yalnız dosyası bu bilgisayarda bulunan örnekler (veri seti görüntüleri repoya girmez)."""
    pool = Path(load_config()["paths"]["genimage_pool"])
    samples = [{**x, "file": pool / x["path"]} for x in json.loads(path.read_text(encoding="utf-8"))]
    return [x for x in samples if x["file"].is_file()]


def error_response(code: str, status: int | None = None) -> Response:
    default_status, title = ERRORS[code]
    status = status or default_status
    response = jsonify(type="about:blank", title=title, status=status, code=code)
    response.status_code, response.mimetype = status, "application/problem+json"
    if code == "busy":
        response.headers["Retry-After"] = "5"
    return response


def create_app(load=load_analyzer, samples: list[dict] | None = None, queue: security.Queue | None = None) -> Flask:
    app = Flask(__name__, static_folder="page", static_url_path="/static")
    app.json.ensure_ascii = False
    app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 1024
    security.install(app)
    model, queue = Model(load), queue or security.Queue()
    sample_by_id = {x["id"]: x for x in (load_samples() if samples is None else samples)}

    # ---------- hatalar ----------
    app.register_error_handler(InputError, lambda e: error_response(e.code))
    app.register_error_handler(security.Busy, lambda e: error_response("busy"))
    app.register_error_handler(ModelUnavailable, lambda e: error_response("model"))

    @app.errorhandler(HTTPException)
    def http_error(e):
        response = error_response({413: "too_large", 403: "forbidden"}.get(e.code, "bad_request"), e.code)
        if getattr(e, "valid_methods", None):
            response.headers["Allow"] = ", ".join(e.valid_methods)
        return response

    @app.errorhandler(Exception)
    def unexpected_error(e):
        print(f"Hata: {type(e).__name__}: {e}", flush=True)
        return error_response("model", 500)

    # ---------- sayfa ----------
    @app.get("/")
    def page():
        return app.send_static_file("index.html")

    # ---------- API ----------
    def analyze(read_data):
        """Model pikselleri inceler; dosyanın kendi kaynak bilgisi (C2PA, meta veri) ayrıca okunup karta eklenir."""
        with queue.enter():
            data = read_data()
            photo = read_photo(data)
            card = with_provenance(model(photo.img, photo.file_format)["card"], read_provenance(data, photo.file_format))
            return jsonify(card=card, text=explain(card), text_en=explain(card, "en"))

    def request_body():
        return request.get_data(cache=False)

    def sample_file(sample_id):
        return sample_by_id[sample_id]["file"] if sample_id in sample_by_id else abort(404)

    @app.get(f"{API_ROOT}/health")
    def health():
        return jsonify(service="realis", ready=model.ready, failed=model.error is not None)

    @app.post(f"{API_ROOT}/analyses")
    def analyze_photo():
        return analyze(request_body)

    @app.post(f"{API_ROOT}/previews")
    def preview():
        with queue.enter():
            return Response(make_preview(read_photo(request_body()).img), mimetype="image/jpeg")

    @app.get(f"{API_ROOT}/samples")
    def list_samples():
        return jsonify([{k: x[k] for k in ("id", "name", "truth")} for x in sample_by_id.values()])

    @app.get(f"{API_ROOT}/samples/<sample_id>/image")
    def sample_image(sample_id):
        return send_file(sample_file(sample_id))

    @app.post(f"{API_ROOT}/samples/<sample_id>/analyses")
    def analyze_sample(sample_id):
        return analyze(sample_file(sample_id).read_bytes)

    @app.get(f"{API_ROOT}/openapi.json")
    def api_document():
        return send_file(HERE / "openapi.json", mimetype="application/json")

    return app
