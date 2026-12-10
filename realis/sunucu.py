"""Realis'i başlatır: realis/Realis.bat ya da `python -m realis.sunucu`.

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

from realis.api import KOK, uygulama
from realis.fotograf import AZAMI_BAYT

KAPI = 8765
TARAYICILAR = ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe")


def sunucu_kur(app, kapi: int):
    return create_server(app, host="127.0.0.1", port=kapi, threads=12, connection_limit=40, channel_timeout=60,
                         ident=None, max_request_body_size=AZAMI_BAYT + 2 ** 16,
                         inbuf_overflow=AZAMI_BAYT + 2 ** 20, outbuf_overflow=2 ** 25)


def acik_mi(kapi: int) -> bool:
    """Kapıda zaten Realis çalışıyor mu?"""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{kapi}{KOK}/health", timeout=2) as r:
            return json.load(r).get("service") == "realis"
    except Exception:
        return False


def bos_kapi(kapi: int) -> int:
    for k in range(kapi, kapi + 20):
        with socket.socket() as s:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):              # Windows: dolu kapıya bağlanmayı engeller
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                s.bind(("127.0.0.1", k))
                return k
            except OSError:
                continue
    raise SystemExit("Boş kapı bulunamadı.")


def pencere_ac(adres: str):
    """Siteyi kendi penceresinde (adres çubuğu olmadan) açar; Edge ya da Chrome yoksa normal tarayıcıda."""
    for kok in filter(None, map(os.environ.get, ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"))):
        for t in TARAYICILAR:
            if (Path(kok) / t).is_file():
                subprocess.Popen([str(Path(kok) / t), f"--app={adres}"])
                return
    webbrowser.open(adres)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kapi", type=int, default=KAPI)
    ap.add_argument("--penceresiz", action="store_true", help="siteyi başlatır, pencere açmaz")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")                # internete hiç çıkılmaz
    if acik_mi(a.kapi):
        print("Realis zaten açık.")
        if not a.penceresiz:
            pencere_ac(f"http://127.0.0.1:{a.kapi}/")
        return
    kapi = bos_kapi(a.kapi)
    adres = f"http://127.0.0.1:{kapi}/"
    sunucu = sunucu_kur(uygulama(), kapi)
    print(f"Realis açık: {adres}\nKapatmak için bu pencereyi kapatın.", flush=True)
    if not a.penceresiz:
        pencere_ac(adres)
    try:
        sunucu.run()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
