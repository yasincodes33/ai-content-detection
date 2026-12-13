"""Realis'in güvenlik kuralları: kimden istek alınır, tarayıcıya hangi yasaklar bildirilir, kaç fotoğraf aynı anda işlenir."""
import threading
from contextlib import contextmanager

from flask import Response, abort, request

ALLOWED_HOSTS = {"127.0.0.1", "localhost"}
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob:; font-src 'self'; "
       "connect-src 'self'; manifest-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
HEADERS = {
    "Content-Security-Policy": CSP,                         # yalnız sitenin kendi dosyaları çalışır, dışarıya bağlanılmaz
    "X-Frame-Options": "DENY",                              # site başka bir sitenin içine gömülemez
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=(), browsing-topics=()",
}


class Busy(Exception):
    """Sıra dolu: aynı anda çok fazla fotoğraf yüklendi."""


class Queue:
    """Aynı anda tek fotoğraf işlenir, en çok `size` istek bekler; fazlası geri çevrilir (bellek dolmasın)."""

    def __init__(self, size: int = 6):
        self._slots, self._lock = threading.BoundedSemaphore(size), threading.Lock()

    @contextmanager
    def enter(self):
        if not self._slots.acquire(blocking=False):
            raise Busy
        try:
            with self._lock:
                yield
        finally:
            self._slots.release()


def install(app):
    @app.before_request
    def check_request():
        if request.host.rsplit(":", 1)[0] not in ALLOWED_HOSTS:                     # yalnız bu bilgisayar
            abort(403)
        if ":" in request.path or "\\" in request.path:                              # Windows'un özel dosya adresleri
            abort(404)
        if request.path.startswith("/api/") and request.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site"):
            abort(403)                                                              # başka bir sitenin isteği
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.headers.get("X-Realis") != "1":
            abort(403)

    @app.after_request
    def add_headers(response: Response):
        response.headers.update(HEADERS)
        response.headers["Cache-Control"] = "no-store" if request.path.startswith("/api/") else "no-cache"
        return response
