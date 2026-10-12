"""Görüntü listeleme ve dengeli örnekleme.

Kaynaklar:
  pool  -> işlenmiş GenImage havuzu (sahteler JPEG Q=96 4:4:4, gerçekler byte byte kopya)
  png   -> ValPng kontrol seti (sıkıştırılmamış orijinaller, sadece val)
  tiny  -> Tiny-GenImage (sahteler ham PNG; modele girmeden önce bellekte Q=96'ya çevrilmeli)
"""
import os
import random
from pathlib import Path
from src.config import load_config

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
SOURCES = {"pool": "genimage_pool", "png": "png_control", "tiny": "tiny_genimage"}


def image_dir(gen: str, split: str, cls: str, source: str = "pool") -> Path:
    cfg = load_config()
    sub = cfg["generators"][gen][source]
    if sub is None:
        raise ValueError(f"{gen} için '{source}' kaynağı yok")
    return cfg["paths"][SOURCES[source]] / sub / split / cls


def list_images(gen: str, split: str, cls: str, source: str = "pool") -> list[Path]:
    """Klasördeki görüntüleri sıralı döndürür (boş dosyalar ve .tmp vb. dışlanır)."""
    folder = image_dir(gen, split, cls, source)
    if not folder.exists():
        return []
    with os.scandir(folder) as it:
        paths = [Path(e.path) for e in it
                 if e.is_file() and e.stat().st_size > 0
                 and os.path.splitext(e.name)[1].lower() in IMG_EXT]
    return sorted(paths)


def sample_files(files: list[Path], n: int | None, seed: int | None = None) -> list[Path]:
    """Sıkıştırma notebook'undaki örneklemeyle aynı: sırala, sabit tohumla karıştır, ilk n."""
    seed = load_config()["seed"] if seed is None else seed
    files = sorted(files)
    if n is not None and n < len(files):
        random.Random(seed).shuffle(files)
        files = files[:n]
    return files


def sample_balanced(gen: str, split: str, n: int | None,
                    source: str = "pool", seed: int | None = None) -> dict[str, list[Path]]:
    """Gerçek ve sahteden eşit sayıda örnek: n (veya None ise küçük sınıfın tamamı)."""
    ai = list_images(gen, split, "ai", source)
    nature = list_images(gen, split, "nature", source)
    k = min(len(ai), len(nature)) if n is None else min(n, len(ai), len(nature))
    if n is not None and k < n:
        print(f"UYARI: {gen}/{split} için sınıf başına {k:,} örnek var (istenen {n:,})")
    return {"ai": sample_files(ai, k, seed), "nature": sample_files(nature, k, seed)}

def png_control_set(gen: str) -> dict[str, list[Path]]:
    """Format bias testi: sahteler ValPng'den (orijinal PNG), gerçekler havuzdan.

    ValPng'deki val/nature klasörleri havuzdakiyle byte byte aynı (sadece uzantı farklı),
    bu yüzden gerçekler her jeneratörde tek kaynaktan, havuzdan alınır.
    Karşılaştırma: aynı gerçekler + PNG sahteler  vs.  aynı gerçekler + Q=96 sahteler.
    """
    return {"ai": list_images(gen, "val", "ai", "png"),
            "nature": list_images(gen, "val", "nature", "pool")}
    
