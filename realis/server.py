"""Realis'i başlatır: realis/Realis.bat ya da `python -m realis.server`.

Site yalnız bu bilgisayardan açılır (127.0.0.1). Sunucu waitress'tir; istekler diske taşmasın diye ara bellek sınırları
en büyük fotoğraftan geniş tutulur.
"""
import argparse
import json
import os
import socket
import subprocess
import urllib.request
import webbrowser
from pathlib import Path

from waitress import create_server

from realis.api import API_ROOT, create_app
from realis.photo import MAX_BYTES

PORT = 8765
BROWSERS = ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe")


def build_server(app, port: int):
    return create_server(app, host="127.0.0.1", port=port, threads=12, connection_limit=40, channel_timeout=60,
                         ident=None, max_request_body_size=MAX_BYTES + 2 ** 16,
                         inbuf_overflow=MAX_BYTES + 2 ** 20, outbuf_overflow=2 ** 25)


def is_running(port: int) -> bool:
    """Bu kapıda zaten Realis çalışıyor mu?"""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{API_ROOT}/health", timeout=2) as r:
            return json.load(r).get("service") == "realis"
    except Exception:
        return False


def free_port(start: int) -> int:
    for port in range(start, start + 20):
        with socket.socket() as s:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):              # Windows: dolu kapıya bağlanmayı engeller
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise SystemExit("Boş kapı bulunamadı.")


def open_window(url: str):
    """Siteyi kendi penceresinde (adres çubuğu olmadan) açar; Edge ya da Chrome yoksa normal tarayıcıda."""
    for folder in filter(None, map(os.environ.get, ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"))):
        for name in BROWSERS:
            browser = Path(folder) / name
            if browser.is_file():
                subprocess.Popen([str(browser), f"--app={url}"])
                return
    webbrowser.open(url)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-window", action="store_true", help="siteyi başlatır, pencere açmaz")
    args = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")                # internete hiç çıkılmaz
    if is_running(args.port):
        print("Realis zaten açık.")
        if not args.no_window:
            open_window(f"http://127.0.0.1:{args.port}/")
        return
    port = free_port(args.port)
    url = f"http://127.0.0.1:{port}/"
    server = build_server(create_app(), port)
    print(f"Realis açık: {url}\nKapatmak için bu pencereyi kapatın.", flush=True)
    if not args.no_window:
        open_window(url)
    try:
        server.run()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
