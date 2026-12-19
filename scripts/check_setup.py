"""Realis kurulumunu çevrimdışı denetler. Depo kökünde python scripts/check_setup.py."""
import argparse
import hashlib
import json
import os
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def verify(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 uyuşmuyor: {path}")


def versions(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.partition("#")[0].strip()
        if line.startswith("-r "):
            yield from versions(path.parent / line[3:].strip())
        elif "==" in line:
            yield line.split("==", 1)


def check_assets():
    from src.config import load_config, model_cache
    from src.model_assets import DINO_FILES, DINO_REPO, DINO_REVISION

    paths = load_config()["paths"]
    folder = paths["results"] / "g3w3" / "w3i"
    zones = json.loads((folder / "zones_g3w3.json").read_text(encoding="utf-8"))
    if zones["model"] != "params_g3w3.npz" or not zones["lower"] < zones["upper"]:
        raise ValueError("G3-W3 adı veya eşikleri geçersiz.")
    verify(folder / "params_g3w3.npz", zones["sha256"])
    print("G3-W3 ağırlıkları eşik dosyasıyla eşleşti.")
    snap = model_cache() / ("models--" + DINO_REPO.replace("/", "--")) / "snapshots" / DINO_REVISION
    for name, digest in DINO_FILES.items():
        verify(snap / name, digest)
    print(f"DINOv3 doğrulandı: {DINO_REVISION}")
    samples = json.loads((ROOT / "realis/samples.json").read_text(encoding="utf-8"))
    count = sum((paths["genimage_pool"] / s["path"]).is_file() for s in samples)
    print(f"İsteğe bağlı örnekler: {count}/{len(samples)}. Yüklenen fotoğraflar için GenImage gerekmez.")


def smoke_test():
    from PIL import Image
    from src.app.analyze import Analyzer

    card = Analyzer("cpu")(Image.new("RGB", (320, 256), "gray"))["card"]
    if card["model"] != "g3w3" or card["decision"] not in ("real", "unsure", "ai"):
        raise ValueError("Beklenmeyen kart çıktısı.")
    print("CPU üzerinde örnek kart üretildi.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Modeli CPU üzerinde yükleyip bir deneme yapar.")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    if sys.version_info < (3, 11):
        print("Python 3.12 önerilir. Denetim için en az 3.11 gerekli.")
        return 1
    errors = []
    print(f"Python {sys.version.split()[0]} (referans 3.12.7)")
    for name, target in dict(versions(ROOT / "requirements/realis.txt")).items():
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            errors.append(f"Eksik paket: {name}=={target}")
            continue
        if actual.split("+")[0] != target:
            print(f"Sürüm uyarısı: {name} {actual}, referans {target}")
    try:
        check_assets()
        if args.smoke and not errors:
            smoke_test()
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    for problem in errors:
        print(f"Hata: {problem}", file=sys.stderr)
    if errors:
        print("Kurulum adımları için docs/setup.md dosyasına bakın.", file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
