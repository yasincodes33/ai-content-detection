"""Realis'in güvenlik kuralları: kimden istek alınır, tarayıcıya hangi yasaklar bildirilir, kaç fotoğraf aynı anda işlenir."""
import threading
from contextlib import contextmanager

from flask import Response, abort, request

EVLER = {"127.0.0.1", "localhost"}
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob:; font-src 'self'; "
       "connect-src 'self'; manifest-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
BASLIKLAR = {
    "Content-Security-Policy": CSP,                         # yalnız sitenin kendi dosyaları çalışır, dışarıya bağlanılmaz
    "X-Frame-Options": "DENY",                              # site başka bir sitenin içine gömülemez
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=(), browsing-topics=()",
}


class Mesgul(Exception):
    """Sıra dolu: aynı anda çok fazla fotoğraf yüklendi."""


class Sira:
    """Aynı anda tek fotoğraf işlenir, en çok `yer` istek bekler; fazlası geri çevrilir (bellek dolmasın)."""

    def __init__(self, yer: int = 6):
        self._yer, self._tek = threading.BoundedSemaphore(yer), threading.Lock()

    @contextmanager
    def gir(self):
        if not self._yer.acquire(blocking=False):
            raise Mesgul
        try:
            with self._tek:
                yield
        finally:
            self._yer.release()


def kur(app):
    @app.before_request
    def denetle():
        if request.host.rsplit(":", 1)[0] not in EVLER:                             # yalnız bu bilgisayar
            abort(403)
        if ":" in request.path or "\\" in request.path:                              # Windows'un özel dosya adresleri
            abort(404)
        if request.path.startswith("/api/") and request.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site"):
            abort(403)                                                              # başka bir sitenin isteği
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get("X-Realis") != "1":
            abort(403)

    @app.after_request
    def basliklar(r: Response):
        r.headers.update(BASLIKLAR)
        r.headers["Cache-Control"] = "no-store" if request.path.startswith("/api/") else "no-cache"
        return r
