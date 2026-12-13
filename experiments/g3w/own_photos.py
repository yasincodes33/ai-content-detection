"""S1 fotoğraflarını adlarını saklamadan eşleştirir.

İlk kayıt: python -m experiments.g3w.own_photos
Önceki çıkarımın sıralaması yalnız ilk kayıtta kullanılır. Kayıt features/ altında yereldir.
"""
import csv
import hashlib
import json

from experiments.g3w.paths import FEATURES, OWN_PHOTOS, RESULTS

INDEX = FEATURES / "own60_identity.json"


def photo_paths(folder, index, keys, *, register=False):
    """Anahtar sırasıyla dosya yollarını döndürür. Değişen içerikte çıkarımı durdurur."""
    files = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}), key=str)
    if len(files) != len(keys) or not keys or len(set(keys)) != len(keys):
        raise ValueError("S1 fotoğraf sayısı veya anahtar listesi geçersiz.")
    by_hash = {}
    for path in files:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest in by_hash:
            raise ValueError("S1 klasöründe yinelenen fotoğraf var.")
        by_hash[digest] = path

    if register:
        mapping = dict(zip(keys, by_hash, strict=True))
        index.parent.mkdir(parents=True, exist_ok=True)
        with index.open("x", encoding="utf-8") as stream:
            json.dump(mapping, stream, indent=2)
    elif not index.is_file():
        raise FileNotFoundError("S1 yerel kaydı yok. Önce özgün sırayı doğrulayıp python -m experiments.g3w.own_photos çalıştırın.")
    else:
        mapping = json.loads(index.read_text(encoding="utf-8"))
    if list(mapping) != keys or set(mapping.values()) != set(by_hash):
        raise ValueError("S1 dosya içeriği veya anahtar sırası yerel kayıtla uyuşmuyor.")
    return [by_hash[mapping[key]] for key in keys]


if __name__ == "__main__":
    with (RESULTS / "own60.csv").open(encoding="utf-8") as stream:
        keys = [row["key"] for row in csv.DictReader(stream)]
    if keys != [f"own60_{i:02d}" for i in range(60)]:
        raise ValueError("S1 için 60 özgün anahtar bekleniyor.")
    photo_paths(OWN_PHOTOS, INDEX, keys, register=True)
    print("S1 için yerel içerik kaydı oluşturuldu.")
