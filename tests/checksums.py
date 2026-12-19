"""Metin dosyalarının kayıtlı özetini satır sonundan bağımsız karşılaştırır (Windows CRLF, GitHub'daki Linux LF)."""
import hashlib


def same_text(path, digest):
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    return digest in {hashlib.sha256(data).hexdigest() for data in (lf, lf.replace(b"\n", b"\r\n"))}
