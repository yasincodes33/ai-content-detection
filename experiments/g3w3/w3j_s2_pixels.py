"""S2'nin 118 ana görüntüsünü sitenin ortamında 256 × 256'ya indirir; w3j_exam.py çağırır.

Site JPEG'leri libjpeg-turbo (Pillow 13.0.0), analiz ortamı libjpeg 9 (Pillow 10.4.0) ile açar ve pikseller biraz
farklı çıkar. S2 sitenin yolunu ölçtüğü için site ortamı kullanılır. Skor hesaplanmaz.

    realis/.venv/Scripts/python.exe experiments/g3w3/w3j_s2_pixels.py <veri klasörü> <çıktı.npz>
"""
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from experiments.g3w.s2_exam import LISTS, primary_view, verified  # noqa: E402
from realis.photo import read_photo  # noqa: E402
from src.features.transforms import rc256  # noqa: E402


def main(root, output):
    table = verified(root, "S2.csv", LISTS["S2.csv"]).decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(table), delimiter=";"))
    pictures = [np.asarray(rc256(primary_view(read_photo(verified(root, r["dosya"], r["sha256"])).img, r["grup"]))) for r in rows]
    np.savez(output, pictures=np.stack(pictures), y=np.array([r["grup"] == "YZ" for r in rows], int))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
