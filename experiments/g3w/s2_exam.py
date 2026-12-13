"""S2. Kontrol ve sentetik deneme gerçek sınavı başlatmaz. Bkz. docs/s2.md."""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

LISTS = {
    "S2.csv": "e491f428d6f2da9c6860afd2698315f4eb56bccf6f517ce42633504788ffb94e",
    "esler.csv": "4c0995332d456d9a3993c2b46426a7a0ef0427a20cf15c36212f066c9e9d9aec",
}
ASSETS = {
    "g2_g3/params_g3.npz": "d053916aa1c39ddd5be48709a1cc9085540fbb65b15b1687c89c9147a54d9416",
    "g4/full/lr_1.00e-02.npz": "ffbcf74c001224f20fdf116168f892fe0793d95102dcf91ed85bd5ae49f25607",
    "g4/full/scaler.npz": "d1b4744f0c01f0b6f9e4714a156041a96cd675dacbe095780d234822a6b7effb",
    "g7/calibrators.json": "fc5108b4df248cacacca75bc5fadffa1d0023f629d5ecb19633ecdb98371b8e6",
    "g7b/thresholds.json": "e502da763445bc9e07238d6fcc35da9d5a526da338d80f969950e2a063fda3ab",
    "g3w/zones_g3w.json": "58665090bc4a2106a46c3412d6cccaa1c144cd5c585d0e288d5eaef646b180b1",
    "g3w/zones_g3w2.json": "d9bb8e25f571c0d16345f85a7494f77cfe0a6d76246ec037cede034ef81db41d",
}
MODELS = ("g3", "g3w", "g3w2")
LABELS = ("real", "unsure", "ai")


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def verified(root, file, expected):
    path = (root / file).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Veri dizini dışında dosya: {file}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 uyuşmuyor: {file}")
    return data


def assets():
    from experiments.g3w.paths import RESULTS
    from src.config import model_cache
    from src.model_assets import DINO_FILES, DINO_REPO, DINO_REVISION

    snapshot = model_cache() / ("models--" + DINO_REPO.replace("/", "--")) / "snapshots" / DINO_REVISION
    for files, root in [(ASSETS, RESULTS.parent), (DINO_FILES, snapshot)]:
        for name, expected in files.items():
            if digest(root / name) != expected:
                raise ValueError(f"Model dosyası değişmiş: {name}")
    hashes = {**ASSETS, **DINO_FILES}
    for name in ("g3w", "g3w2"):
        file = f"params_{name}.npz"
        expected = json.loads((RESULTS / f"zones_{name}.json").read_text(encoding="utf8"))["sha256"]
        if digest(RESULTS / file) != expected:
            raise ValueError(f"Ağırlık değişmiş: {file}")
        hashes[file] = expected
    return hashes


def inventory(root, own):
    from realis.photo import read_photo

    def table(name):
        data = verified(root, name, LISTS[name])
        return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig")), delimiter=";"))

    rows, pairs = table("S2.csv"), table("esler.csv")
    by_id = {r["id"]: r for r in rows}
    sources = {r["id"]: r for r in pairs}
    if len(by_id) != 118 or len(sources) != 10:
        raise ValueError("S2 liste boyutu hatalı")
    for key, p in sources.items():
        if by_id[key]["dosya"] != p["whatsapp"] or by_id[key]["grup"] != "whatsapp":
            raise ValueError(f"Eşleşme hatası: {key}")
        rows.append(dict(by_id[key], dosya=p["kaynak"], sha256=p["kaynak_sha256"], grup="es"))
    seen = {digest(p) for p in own.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".heic"}}
    if len(seen) != 60:
        raise ValueError("S1 için 60 farklı kaynak gerekli")
    for r in rows:
        if r["sha256"] in seen:
            raise ValueError(f"S1 veya S2 tekrarı: {r['id']}")
        seen.add(r["sha256"])
        photo = read_photo(verified(root, r["dosya"], r["sha256"]))
        x, y = int(r["en"]), int(r["boy"])
        if r["grup"] == "es":
            if photo.img.width <= x or photo.img.height <= y:
                raise ValueError(f"Eş boyut hatası: {r['id']}")
            r["en"], r["boy"] = map(str, photo.img.size)
        elif photo.img.size != (x, y):
            raise ValueError(f"Boyut değişmiş: {r['id']}")
    return rows


def primary_view(img, group):
    if group == "YZ" and img.width > img.height:
        return img.crop((0, 0, img.width, round(img.height * 0.88)))
    return img


class Engine:
    def __init__(self):
        import c2pa  # noqa: F401  Eksik okuyucu sessizce atlanmasın.
        import torch
        from experiments.g3w.final_exam import Models
        from src.app.analyze import Analyzer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.models = Models()
        self.site = Analyzer(self.device)

    def pixels(self, img):
        import torch
        from experiments.g3w.final_exam import MODELS as columns, G4, ZONES
        from src.app.analyze import KEYS, to_tensor

        with torch.inference_mode():
            out = self.site.backbone(to_tensor(self.site.prep.geometry(img))[None])
            x = np.concatenate([out[k][0].float().cpu().numpy() for k in KEYS])
        scores = self.models.score(x[None])
        if scores.shape != (1, 4) or not np.isfinite(scores).all():
            raise ValueError("Geçersiz model skoru")
        zones = self.models.zones(scores)
        return {**{m: ZONES[z[0]] for m, z in zones.items()},
                **{m + "_score": float(scores[0, c]) for m, c in columns.items()},
                "g4_score": float(scores[0, G4])}

    def evaluate(self, row, data):
        from realis.photo import read_photo
        from src.explain.card import with_provenance
        from src.explain.provenance import read_provenance

        photo = read_photo(data)
        img = photo.img
        original = self.pixels(img)
        view = primary_view(img, row["grup"])
        main = original if view is img else self.pixels(view)
        card = self.site(img, photo.file_format)["card"]
        label = read_provenance(data, photo.file_format)
        final = with_provenance(card, label)
        return {**{k: row[k] for k in ("id", "grup", "kaynak", "konu", "yon")},
                "crop_px": img.height - view.height, **main,
                **{"raw_" + k: v for k, v in original.items()},
                "site_pixel": card["decision"], "site_score": card["score"],
                "site_final": final["decision"], "kind": label["kind"],
                "method": label["method"], "signed": label["signed"]}


def counts(rows, key):
    return {label: sum(r[key] == label for r in rows) for label in LABELS}


def criteria(old, new, old_u, new_u, fp):
    # exam_results.csv, S1: G3 12/60, G3-W2 2/60 kararsız.
    delta = (2 + new_u) - (12 + old_u)
    return {"rule_2": new >= old, "rule_4": delta <= 10, "combined_unsure_delta_pp": delta,
            "targets_only": {"hit_70": new >= 55, "false_alarm_15": fp <= 6}}


def summarize(rows):
    from experiments.g3w.final_exam import wilson
    from sklearn.metrics import roc_auc_score

    main = [r for r in rows if r["grup"] != "es"]
    ai = [r for r in main if r["grup"] == "YZ"]
    real = [r for r in main if r["grup"] != "YZ"]
    topics = sorted({r["konu"] for r in ai})
    cropped = [r for r in main if r["crop_px"]]
    if (len(main), len(ai), len(topics), len(cropped)) != (118, 78, 60, 18):
        raise ValueError("Eksik veya yanlış deney grubu")
    groups = {"real": real, "ai": ai, "crop": cropped}
    for field in ("grup", "kaynak", "yon"):
        for value in sorted({r[field] for r in main}):
            groups[field + "_" + value] = [r for r in main if r[field] == value]
    report = {}
    topic_rates = {}
    for m in (*MODELS, "site_pixel", "site_final"):
        table = {g: counts(sub, m) for g, sub in groups.items()}
        n = len(main) - sum(r[m] == "unsure" for r in main)
        tp, fp = table["ai"]["ai"], table["real"]["ai"]
        item = {"counts": table, "coverage_pct": 100*n/118,
                "answered_accuracy_pct": 100*(tp + table["real"]["real"])/n if n else None,
                "hit_pct": 100*tp/78, "false_alarm_pct": 100*fp/40,
                "hit_ci95_pct": wilson(tp, 78), "false_alarm_ci95_pct": wilson(fp, 40)}
        if m in MODELS:
            item["auc"] = float(roc_auc_score([r["grup"] == "YZ" for r in main],
                                              [r[m + "_score"] for r in main]))
            item["uncropped_18"] = counts(cropped, "raw_" + m)
            topic_rates[m] = np.array([np.mean([r[m] == "ai" for r in ai if r["konu"] == t])
                                       for t in topics])
            item["equal_topic_hit_pct"] = float(topic_rates[m].mean()*100)
        report[m] = item
    delta = 100*(topic_rates["g3w2"] - topic_rates["g3"])
    samples = np.random.default_rng(42).choice(delta, (10000, len(delta))).mean(axis=1)
    report["topic_delta_pp"] = {"mean": float(delta.mean()), "ci95": np.percentile(samples, [2.5, 97.5]).tolist()}
    report["acceptance"] = criteria(counts(ai, "g3")["ai"], counts(ai, "g3w2")["ai"],
                                    counts(real, "g3")["unsure"], counts(real, "g3w2")["unsure"],
                                    counts(real, "g3w2")["ai"])
    report["site"] = {"pixel_disagreements": sum(r["raw_g3w2"] != r["site_pixel"] for r in main),
                      "changed_ai": sum(r["site_pixel"] != r["site_final"] for r in ai),
                      "changed_real": sum(r["site_pixel"] != r["site_final"] for r in real)}
    report["paired_hits"] = {
        name: [r["id"] for r in ai if (r["g3"] == "ai", r["g3w2"] == "ai") == pattern]
        for name, pattern in {"both": (True, True), "only_g3": (True, False),
                              "only_g3w2": (False, True), "neither": (False, False)}.items()
    }
    for group, subset in (("real", real), ("ai", ai)):
        report["site"][group] = {
            "signed_c2pa": sum(r["method"] == "c2pa" and bool(r["signed"]) for r in subset),
            "invalid": sum(r["kind"] == "invalid" for r in subset),
            "changed_ids": [r["id"] for r in subset if r["site_pixel"] != r["site_final"]],
        }
    return report


def comparisons(rows):
    source = {r["id"]: r for r in rows if r["grup"] == "es"}
    targets = [r["id"] for r in rows if r["grup"] == "whatsapp"]
    if len(rows) != 128 or len(source) != 10 or len(targets) != 10 or set(targets) != set(source):
        raise ValueError("10 farklı WhatsApp çifti gerekli")
    pairs = []
    for wa in rows:
        if wa["grup"] != "whatsapp":
            continue
        original = source[wa["id"]]
        row = {"id": wa["id"]}
        for m in (*MODELS, "site_final"):
            row[m + "_source"] = original[m]
            row[m + "_whatsapp"] = wa[m]
            if m in MODELS:
                row[m + "_delta"] = wa[m + "_score"] - original[m + "_score"]
        pairs.append(row)
    return pairs


def save_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def synthetic():
    from PIL import Image

    engine = Engine()
    for size, group in [((512, 320), "YZ"), ((320, 512), "YZ"), ((512, 320), "orijinal")]:
        buf = io.BytesIO()
        Image.new("RGB", size, (42, 99, 137)).save(buf, "JPEG")
        result = engine.evaluate(dict(id="demo", grup=group, kaynak="demo", konu="", yon="demo"), buf.getvalue())
        if result["site_pixel"] != result["raw_g3w2"] or result["site_final"] != result["site_pixel"]:
            raise ValueError("Sentetik görüntüde Realis kararı uyuşmuyor")
    print("Sentetik deneme tamamlandı.", engine.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "dry_run", "exam"], nargs="?", default="check")
    parser.add_argument("--confirm")
    args = parser.parse_args()
    if args.mode == "exam" and args.confirm != LISTS["S2.csv"][:12]:
        parser.error("Gerçek sınav için --confirm ile S2.csv SHA-256 ilk 12 karakteri gerekli.")
    from experiments.g3w.paths import DATA, OWN_PHOTOS
    from importlib.metadata import version

    root = DATA / "Sinav Seti"
    output = DATA / "S2_sonuclari"
    if args.mode == "exam" and output.exists():
        raise FileExistsError("S2 koşu dizini zaten var. Önceki koşuyu inceleyin.")
    hashes = assets()
    if args.mode == "dry_run":
        return synthetic()
    rows = inventory(root, OWN_PHOTOS)
    versions = {n: version(n) for n in ("torch", "transformers", "numpy", "pillow", "c2pa-python")}
    if args.mode == "check":
        print("118 ana görüntü, 10 eş, 60 S1 kaynağı ve model özetleri doğrulandı. Puanlama yapılmadı.")
        return
    engine = Engine()
    output.mkdir(exist_ok=False)
    save_json(output / "run.json", {"lists": LISTS, "assets": hashes, "device": engine.device,
                                    "versions": versions, "script_sha256": digest(Path(__file__))})
    results = []
    with (output / "progress.jsonl").open("x", encoding="utf8") as f:
        for row in rows:
            result = engine.evaluate(row, verified(root, row["dosya"], row["sha256"]))
            f.write(json.dumps(result, allow_nan=False) + "\n")
            f.flush()
            results.append(result)
    save_csv(output / "predictions.csv", [r for r in results if r["grup"] != "es"])
    save_csv(output / "pairs.csv", comparisons(results))
    save_json(output / "summary.json", summarize(results))
    print("Tamamlandı.", output)


if __name__ == "__main__":
    main()
