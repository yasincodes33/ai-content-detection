"""Sitenin ve analiz ortamının görüntü okuyucuları aynı kararı veriyor mu? Protokol: docs/w3p_protocol.md.

    realis/.venv/Scripts/python.exe experiments/g3w3/w3p_reader_gap.py read site
    python experiments/g3w3/w3p_reader_gap.py read analysis
    python experiments/g3w3/w3p_reader_gap.py score
Çıktı: results/g3w3/w3p/ (w3p_images.csv.gz, w3p_groups.csv, w3p_run.json). Pikseller Git dışında, features/g3w3/w3p/.
"""
import hashlib
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import PIL  # noqa: E402
from PIL import Image, ImageOps, features  # noqa: E402

from experiments.g3w.extract_features import iter_images  # noqa: E402
from experiments.g3w.paths import DATA  # noqa: E402
from src.features.transforms import rc256  # noqa: E402

OUT, PIXELS = REPO / "results/g3w3/w3p", REPO / "features/g3w3/w3p"
PROTOCOL = REPO / "docs/w3p_protocol.md"
PILLOW = {"site": "13.0.0", "analysis": "10.4.0"}
MIN_SIDE, QWEN_PROMPTS, SEED, BATCH = 128, 30, 0, 32
MAX_CHANGED, MAX_SHIFT = 2.0, 1.0                     # protokoldeki okuma kuralı (yüzde, puan)
SETS = ("reddit_dev", "openfake_dev", "fodb_dev")


def development_rows():
    """Okunacak geliştirme görüntüleri; sıra iki ortamda aynıdır."""
    parts = {}
    for name in SETS:
        rows = pd.read_csv(REPO / f"results/g3w/{name}.csv")
        if name == "fodb_dev":
            rows = rows[rows.source.eq("fodb_orig")]
        rows = rows[rows.short_side.ge(MIN_SIDE)].reset_index(drop=True)
        rows["group"] = rows.source if name != "openfake_dev" else np.where(rows.y.eq(1), "openfake_ai", "openfake_real")
        parts[name] = rows
    qwen = pd.read_csv(REPO / "results/g3w3/w3d/dataset_M2_D1.csv")
    qwen = qwen[qwen.split.eq("select")]
    prompts = np.random.default_rng(SEED).choice(np.sort(qwen.prompt_id.unique()), QWEN_PROMPTS, replace=False)
    qwen = qwen[qwen.prompt_id.isin(prompts)].reset_index(drop=True)
    qwen["key"], qwen["group"] = qwen.source_path, np.where(qwen.y.eq(1), "qwen_ai", "qwen_real")
    parts["qwen_select"] = qwen
    return parts


def raw_files(name, rows):
    """(sıra, dosyanın baytları)"""
    if name == "qwen_select":
        for i, path in enumerate(rows.key):
            yield i, (DATA / path).read_bytes()
    else:
        for i, data, _ in iter_images(name, rows, np.zeros(len(rows), bool)):
            yield i, data


def to_pixels(data):
    with Image.open(io.BytesIO(data)) as image:
        file_format = image.format
        return np.asarray(rc256(ImageOps.exif_transpose(image).convert("RGB"))), file_format


def check_site(data, pixels):
    """Sitenin kendi kodu aynı pikselleri vermeli. Dosyayı kabul etmiyorsa nedeni döner."""
    from realis.photo import InputError, read_photo
    try:
        photo = read_photo(data)
    except InputError as error:
        return error.code
    if not np.array_equal(pixels, rc256(photo.img)):
        raise ValueError("Okuma sitenin kodundan farklı")
    return ""


def read(environment):
    if PIL.__version__ != PILLOW[environment]:
        raise RuntimeError(f"{environment} ortamı Pillow {PILLOW[environment]} bekliyor, bulunan {PIL.__version__}")
    PIXELS.mkdir(parents=True, exist_ok=True)

    def job(item):
        i, data = item
        pixels, file_format = to_pixels(data)
        refused = check_site(data, pixels) if environment == "site" else ""
        return i, pixels, file_format, hashlib.sha256(data).hexdigest(), refused

    for name, rows in development_rows().items():
        pixels = np.zeros((len(rows), 256, 256, 3), np.uint8)
        formats, hashes, refusals = ([""] * len(rows) for _ in range(3))
        chunk = []

        def flush(pool):
            for i, picture, file_format, digest, refused in pool.map(job, chunk):
                pixels[i], formats[i], hashes[i], refusals[i] = picture, file_format, digest, refused
            chunk.clear()

        with ThreadPoolExecutor(4) as pool:
            for item in raw_files(name, rows):
                chunk.append(item)
                if len(chunk) == BATCH:
                    flush(pool)
            flush(pool)
        assert all(hashes), f"{name}: okunmayan görüntü var"
        np.savez(PIXELS / f"{name}_{environment}.npz", pixels=pixels, formats=np.array(formats), hashes=np.array(hashes),
                 keys=rows.key.to_numpy(str), refusals=np.array(refusals))
        print(name, len(rows), "okundu", flush=True)
    versions = dict(pillow=PIL.__version__, jpeg=features.version("jpg"), jpeg_turbo=bool(features.check_feature("libjpeg_turbo")),
                    webp=features.version("webp"))
    (PIXELS / f"versions_{environment}.json").write_text(json.dumps(versions), encoding="utf-8")


def model_scores(pixels, analyzer):
    import torch

    from src.app.analyze import KEYS
    scores = []
    for i in range(0, len(pixels), BATCH):
        with torch.inference_mode():
            x = torch.from_numpy(pixels[i:i + BATCH]).permute(0, 3, 1, 2)
            out = analyzer.backbone(x)
            scores.append(np.asarray(analyzer.head(np.concatenate([out[k].float().cpu().numpy() for k in KEYS], 1))))
    return np.concatenate(scores)


def decisions(scores, limits):
    return np.select([scores >= limits["upper"], scores <= limits["lower"]], ["ai", "real"], "unsure")


def summary(t, name):
    """Bir görüntü grubunda iki okuyucunun farkı; oranlar yüzde."""
    gap = (t.score_site - t.score_analysis).abs()
    changed, pair = t.decision_site != t.decision_analysis, t.decision_site + t.decision_analysis
    share = {env: 100 * t[f"decision_{env}"].eq("ai").mean() for env in PILLOW}
    return dict(group=name, n=len(t), same_pixels=100 * t.pixel_gap.eq(0).mean(), mean_pixel_gap=t.pixel_gap.mean(),
                median_gap=gap.median(), p99_gap=gap.quantile(.99), largest_gap=gap.max(),
                mean_signed_gap=(t.score_site - t.score_analysis).mean(), changed=int(changed.sum()), changed_rate=100 * changed.mean(),
                direct_flips=int(pair.isin(["aireal", "realai"]).sum()), ai_share_analysis=share["analysis"], ai_share_site=share["site"],
                ai_share_shift=share["site"] - share["analysis"])


def score():
    from src.app.analyze import Analyzer
    limits = json.loads((REPO / "results/g3w3/w3i/zones_g3w3.json").read_text(encoding="utf-8"))
    analyzer, tables = Analyzer("cuda"), []
    for name, rows in development_rows().items():
        files = {env: np.load(PIXELS / f"{name}_{env}.npz") for env in PILLOW}
        for field in ("keys", "hashes", "formats"):
            assert np.array_equal(files["site"][field], files["analysis"][field]), f"{name}: {field} iki ortamda farklı"
        table = pd.DataFrame(dict(image_set=name, group=rows.group, y=rows.y, sha256=files["site"]["hashes"], file_format=files["site"]["formats"]))
        pictures = {env: f["pixels"] for env, f in files.items()}
        table["pixel_gap"] = [np.abs(a.astype(np.int16) - b).mean() for a, b in zip(pictures["site"], pictures["analysis"])]
        for env in PILLOW:
            table[f"score_{env}"] = model_scores(pictures[env], analyzer)
            table[f"decision_{env}"] = decisions(table[f"score_{env}"], limits)
        table["refused"] = files["site"]["refusals"]
        tables.append(table)
        print(name, "puanlandı", flush=True)
    t = pd.concat(tables, ignore_index=True)
    refused = t[t.refused.ne("")].groupby(["group", "refused"]).size()
    t = t[t.refused.eq("")].drop(columns="refused")
    rows = [summary(t, "all")] + [summary(part, g) for g, part in t.groupby("group", sort=False)]
    rows += [summary(part, f"format_{f}") for f, part in t.groupby("file_format")]
    groups = pd.DataFrame(rows)
    per_set = groups[groups.group.isin(t.group.unique())]
    png = t[t.file_format.eq("PNG")]
    total = groups.iloc[0]
    small_shift = bool(per_set.ai_share_shift.abs().max() <= MAX_SHIFT)
    expectations = {"1": bool(total.changed_rate <= MAX_CHANGED), "2": bool(total.direct_flips == 0), "3": small_shift,
                    "4": bool(png.pixel_gap.eq(0).all())}
    OUT.mkdir(parents=True, exist_ok=True)
    t.round(5).to_csv(OUT / "w3p_images.csv.gz", index=False)
    groups.round(4).to_csv(OUT / "w3p_groups.csv", index=False)
    run = dict(time=datetime.now().isoformat(timespec="seconds"), protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
               model_sha256=limits["sha256"], images=len(t),
               refused_by_site={" / ".join(k): int(n) for k, n in refused.items()}, expectations=expectations, small_effect=expectations["1"] and small_shift,
               versions={env: json.loads((PIXELS / f"versions_{env}.json").read_text(encoding="utf-8")) for env in PILLOW})
    (OUT / "w3p_run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    print(groups.round(3).to_string(index=False))
    print(json.dumps(run, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    read(sys.argv[2]) if sys.argv[1] == "read" else score()
