"""Etiket okuyucusunun gerçek dosyalarda sınanması (§8.46): eski ve yeni okuyucu aynı dosyalarda yan yana.

Kümeler (hiçbiri sınav kümesi değil):
  - etiket_deneme: kullanıcının yapay zekâ araçlarından indirdiği 3 dosya
  - OpenFake eğitim parçası train-00000 (3.985 görüntü; gerçek ve yapay zekâ, model adıyla)

Çalıştırma (sitenin ortamında; C2PA okuyucusu orada kurulu):
  realis/.venv/Scripts/python.exe -I -X utf8 experiments/provenance/label_scan.py <eski_provenance.py>
"""
import collections
import importlib.util
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.explain.provenance import read_provenance  # noqa: E402

from src.config import load_config  # noqa: E402

PATHS = load_config()["paths"]
LABEL_FILES = PATHS["label_files"]
OPENFAKE_TRAIN = PATHS["openfake_core"] / "train-00000-of-00032-00000.parquet"
OUT = PATHS["results"] / "provenance" / "label_scan.json"
FORMATS = {b"\xff\xd8": "JPEG", b"\x89P": "PNG", b"RI": "WebP"}


def load_old(path: str):
    spec = importlib.util.spec_from_file_location("old_provenance", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.read_provenance


def file_format(data: bytes) -> str:
    return FORMATS.get(data[:2], "JPEG")


def short(result: dict) -> str:
    return f"{result['kind']} | {result['method']} | {result['tool']}"


def main(old_path: str) -> None:
    read_old = load_old(old_path)
    report = {"old_reader": Path(old_path).name, "label_files": {}, "openfake_train0": {}}

    for path in sorted(LABEL_FILES.iterdir()):
        data = path.read_bytes()
        old, new = read_old(data, file_format(data)), read_provenance(data, file_format(data))
        report["label_files"][path.name] = {"old": short(old), "new": short(new), "same": old == new}

    counts = collections.Counter()
    tools = collections.Counter()
    changed = []
    started = time.time()
    table = pq.ParquetFile(OPENFAKE_TRAIN)
    for group in range(table.num_row_groups):
        rows = table.read_row_group(group, columns=["image", "label", "model"]).to_pylist()
        for row in rows:
            data = row["image"]["bytes"]
            old, new = read_old(data, file_format(data)), read_provenance(data, file_format(data))
            truth = row["label"]
            counts[(truth, "old", old["kind"])] += 1
            counts[(truth, "new", new["kind"])] += 1
            if new["kind"] != "none":
                tools[(truth, row["model"], short(new))] += 1
            if old != new:
                changed.append({"truth": truth, "model": row["model"], "old": short(old), "new": short(new)})
    report["openfake_train0"] = {
        "images": sum(v for (t, who, k), v in counts.items() if who == "old"),
        "kinds": {f"{t} / {who} / {k}": v for (t, who, k), v in sorted(counts.items())},
        "labelled": {f"{t} / {m} / {r}": v for (t, m, r), v in sorted(tools.items())},
        "changed": changed[:200],
        "changed_count": len(changed),
        "seconds": round(time.time() - started, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main(sys.argv[1])
