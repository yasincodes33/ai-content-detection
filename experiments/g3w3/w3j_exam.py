"""W3-J: G3-W2 ile dondurulmuş G3-W3'ün kilitli sınavı. TEK SEFER koşulur (docs/w3j_protocol.md).

    python experiments/g3w3/w3j_exam.py dry_run                  # G3-W3 sınav verisinde puanlanmaz
    python experiments/g3w3/w3j_exam.py exam --confirm <özet>    # G3-W3 dosya özetinin ilk 12 karakteri

dry_run yalnız kodu denetler: G3-W2'nin bilinen eski sınav sonuçlarını yeniden üretir, görüntü yolunu
geliştirme bölümünde kayıtlı özelliklerle karşılaştırır.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/g3w3")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from experiments.g3w import common as E  # noqa: E402
from experiments.g3w.final_exam import wilson  # noqa: E402
from experiments.g3w.paths import DATA  # noqa: E402
from src.features import transforms as T  # noqa: E402
from src.models.mlp import load_ensemble  # noqa: E402

MODEL_FILES = {"g3w2": REPO / "results/g3w/params_g3w2.npz", "g3w3": REPO / "results/g3w3/w3i/params_g3w3.npz"}
SITE_PYTHON = REPO / "realis/.venv/Scripts/python.exe"
FROZEN = REPO / "results/g3w3/w3i/w3i_frozen.json"
OUT, CACHE = REPO / "results/g3w3/w3j", REPO / "features/g3w3/w3j"
MUST_BE_COMMITTED = ("experiments/g3w3/w3j_exam.py", "experiments/g3w3/w3j_s2_pixels.py", "docs/w3j_protocol.md", "docs/w3i_expectations.md", "results/g3w3/w3i")
LAYERS = ("L18_avg", "L23_avg", "L24_avg")
QWEN_VIEWS = {"clean": lambda im: im, "jpeg50": lambda im: T.jpeg(im, 50, "4:2:0"), "scale384": lambda im: T.limit_short(im, 384)}

# Beklentilerde kullanılan gruplar (docs/w3j_protocol.md); her grup eşit ağırlık alır.
REAL_GROUPS = ("qwen_clean_real", "docci", "openfake_imagenet", "fodb", "wildaigc_real", "genimage_real", "coco", "frontier_real")
OLD_AI_GROUPS = ("openfake_still", "openfake_video", "wildaigc_ai", "genimage_ai", "cocoai_ai")
UNSEEN_MODELS = ("krea-2/turbo", "luma/agent/uni-1/v1", "microsoft/mai-image-2.5", "recraft/v4.1", "xai/grok-imagine-image/v2.0")
UNSEEN_COMPANIES = ("luma/agent/uni-1/v1", "microsoft/mai-image-2.5", "recraft/v4.1")
BOOTSTRAP = 2000


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# --- Görüntüden özellik ---

def extract(pictures, batch=32):
    """RGB uint8 256 × 256 görüntüler → 3.072 özellik (float16, kayıtlı özelliklerle aynı yol)."""
    import torch
    from src.features.backbones import Backbone
    if not hasattr(extract, "backbone"):
        extract.backbone = Backbone("dinov3_l16")
    parts = []
    for start in range(0, len(pictures), batch):
        pixels = torch.from_numpy(np.stack(pictures[start:start + batch])).permute(0, 3, 1, 2).contiguous()
        output = extract.backbone.safe_call(pixels)
        parts.append(torch.cat([output[layer] for layer in LAYERS], 1).cpu().numpy())
    matrix = np.concatenate(parts).astype(np.float16)
    assert np.isfinite(matrix).all()
    return matrix


def qwen_pictures(path):
    with Image.open(DATA / path) as image:
        rgb = image.convert("RGB")
    return [np.asarray(T.rc256(view(rgb))) for view in QWEN_VIEWS.values()]


def qwen_features(rows, cache=None):
    """(n, 3 görünüm, 3072). cache verilirse parça parça kaydeder, yarıda kalırsa sürer."""
    shape, done = (len(rows), len(QWEN_VIEWS), 3072), np.zeros(len(rows), np.uint8)
    if cache is None:
        values = np.empty(shape, np.float16)
    else:
        cache.mkdir(parents=True, exist_ok=True)
        exists = (cache / "qwen_test.npy").exists()
        values = np.load(cache / "qwen_test.npy", mmap_mode="r+") if exists else np.lib.format.open_memmap(
            cache / "qwen_test.npy", mode="w+", dtype=np.float16, shape=shape)
        done = np.load(cache / "qwen_done.npy") if (cache / "qwen_done.npy").exists() else done
    pending, started = np.flatnonzero(done == 0), time.monotonic()
    with ThreadPoolExecutor(6) as pool:
        for start in range(0, len(pending), 64):
            ids = pending[start:start + 64]
            pictures = [p for views in pool.map(qwen_pictures, rows.path.iloc[ids]) for p in views]
            values[ids] = extract(pictures).reshape(len(ids), len(QWEN_VIEWS), 3072)
            done[ids] = 1
            if cache is not None:
                values.flush()
                np.save(cache / "qwen_done.npy", done)
            if start % 1280 == 0:
                print(f"   Qwen {int(done.sum())} / {len(rows)} ({time.monotonic() - started:.0f} sn)", flush=True)
    assert done.all()
    return values


def s2_features():
    """S2'nin 118 ana görüntüsü. Pikseller sitenin ortamında, geçici klasörde üretilir."""
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "pixels.npz"
        subprocess.run([str(SITE_PYTHON), "-X", "utf8", str(REPO / "experiments/g3w3/w3j_s2_pixels.py"),
                        str(DATA / "Sinav Seti"), str(output)], check=True)
        with np.load(output) as saved:
            pictures, y = saved["pictures"], saved["y"]
    return extract(list(pictures)), y


# --- Sınav kümeleri ---

def part(name, y, group, model="", cluster=None, variant=""):
    n = len(y)
    return pd.DataFrame(dict(exam_set=name, group=group, y=y, model=model, variant=variant,
                             cluster=np.arange(n) if cluster is None else cluster))


def old_sets():
    """Önceden çıkarılmış özellikler: (ad, özellikler, satır bilgisi) üretir."""
    X, _, rows = E.load_set("own60")
    yield X[:, 0], part("S1", np.zeros(len(X), int), "own_photos")

    X, _, rows = E.load_set("openfake_test")
    group = rows.source.replace({"imagenet": "openfake_imagenet"}).to_numpy()
    yield X[:, 0], part("S3", rows.y.to_numpy(), group, rows.model.fillna("").to_numpy())

    X, _, rows = E.load_set("fodb_test")
    yield X[:, 0], part("S4", rows.y.to_numpy(), "fodb", cluster=rows.scene.to_numpy(), variant=rows.source.to_numpy())

    rows = pd.read_csv(E.MAIN_FEATURES / "clean/wildaigc/rows.csv")
    yield E.MainFeatures("clean/wildaigc"), part("S5", rows.label.to_numpy(), np.where(rows.label, "wildaigc_ai", "wildaigc_real"))

    rows = pd.read_csv(E.MAIN_FEATURES / "clean/test_official/rows.csv", usecols=["generator", "label"])
    yield E.MainFeatures("clean/test_official"), part(
        "S6", rows.label.to_numpy(), np.where(rows.label, "genimage_ai", "genimage_real"), rows.generator.to_numpy())

    rows = pd.read_csv(E.MAIN_FEATURES / "clean/cocoai_test/rows.csv", usecols=["generator", "label"])
    yield E.MainFeatures("clean/cocoai_test"), part(
        "S7", rows.label.to_numpy(), np.where(rows.label, "cocoai_ai", "coco"), rows.generator.to_numpy())

    X, _, rows = E.load_set("frontier_test")
    yield X[:, 0], part("S9", rows.y.to_numpy(), np.where(rows.y, "frontier_ai", "frontier_real"), rows.model.to_numpy(),
                        rows.key.str.split("/").str[-1].to_numpy(), rows.source.to_numpy())


def score_all(scorer, X):
    return np.concatenate([np.asarray(scorer(np.asarray(X[i:i + 4096], np.float32)), np.float64) for i in range(0, len(X), 4096)])


def score_table(sets, scorers):
    tables = []
    for X, rows in sets:
        assert len(X) == len(rows)
        for name, scorer in scorers.items():
            rows[name] = score_all(scorer, X)
            assert np.isfinite(rows[name]).all()
        print("  ", rows.exam_set.iloc[0], len(rows), "satır", flush=True)
        tables.append(rows)
    return pd.concat(tables, ignore_index=True)


# --- Ölçüler ---

def decision_rates(table, frozen, models):
    """Grup başına ortak eşikteki YZ oranı ve sitenin üç cevabı."""
    records = []
    for (exam_set, group), g in table.groupby(["exam_set", "group"], sort=False):
        for name in models:
            s, z = g[name].to_numpy(), frozen[name]
            alarms = s >= z["comparison_threshold"]
            low, high = wilson(alarms.sum(), len(s))
            records.append(dict(exam_set=exam_set, group=group, n=len(s), y=int(g.y.iloc[0]), detector=name,
                                ai_rate=100 * alarms.mean(), ai_rate_low=low, ai_rate_high=high,
                                site_real=100 * (s <= z["lower"]).mean(), site_ai=100 * (s >= z["upper"]).mean(),
                                site_unsure=100 * ((s > z["lower"]) & (s < z["upper"])).mean()))
    return pd.DataFrame(records)


def paired_change(table, frozen, groups, column="group", subset=None, rng_seed=42):
    """G3-W3 − G3-W2 farkı (ortak eşikte YZ oranı, puan); gruplar eşit ağırlıklı, kümeler (istem, sahne, görüntü) birlikte örneklenir."""
    data = table if subset is None else table[subset]
    hits = {m: (data[m] >= frozen[m]["comparison_threshold"]).astype(float) for m in MODEL_FILES}
    parts = []
    for group in groups:
        rows = data[column].eq(group)
        assert rows.any(), group
        sums = pd.DataFrame(dict(cluster=data.cluster[rows], difference=hits["g3w3"][rows] - hits["g3w2"][rows])
                            ).groupby("cluster").difference.agg(["sum", "size"])
        parts.append(sums.to_numpy(float))
    rng, draws = np.random.default_rng(rng_seed), np.zeros(BOOTSTRAP)
    for values in parts:
        for b in range(BOOTSTRAP):
            chosen = values[rng.integers(0, len(values), len(values))].sum(0)
            draws[b] += chosen[0] / chosen[1] / len(parts)
    level = {m: np.mean([hits[m][data[column].eq(g)].mean() for g in groups]) for m in MODEL_FILES}
    low, high = np.percentile(draws, [2.5, 97.5])
    return dict(g3w2=100 * level["g3w2"], g3w3=100 * level["g3w3"], change=100 * (level["g3w3"] - level["g3w2"]),
                ci_low=100 * low, ci_high=100 * high)


def balanced_accuracy(table, frozen, model, view):
    s = table[table.exam_set.eq("Q") & table.variant.eq(view)]
    alarms = s[model] >= frozen[model]["comparison_threshold"]
    return 50 * (alarms[s.y.eq(1)].mean() + 1 - alarms[s.y.eq(0)].mean())


def auc_table(table, models):
    pairs = {"qwen_clean": ("qwen_clean_ai", "qwen_clean_real"), "openfake_still": ("openfake_still", "docci"),
             "openfake_video": ("openfake_video", "docci"), "wildaigc": ("wildaigc_ai", "wildaigc_real"),
             "genimage": ("genimage_ai", "genimage_real"), "cocoai": ("cocoai_ai", "coco"), "frontier": ("frontier_ai", "frontier_real")}
    records = []
    for name, (ai, real) in pairs.items():
        rows = table[table.group.isin((ai, real))]
        records.append(dict(pair=name, **{m: 100 * roc_auc_score(rows.y, rows[m]) for m in models}))
    return pd.DataFrame(records)


def expectations(table, frozen, rates, auc):
    """docs/w3i_expectations.md'deki sekiz beklenti; tanımlar docs/w3j_protocol.md'de."""
    qwen = paired_change(table, frozen, ["qwen_clean_ai"])
    false_alarm = paired_change(table, frozen, REAL_GROUPS)
    fodb = rates[rates.group.eq("fodb") & rates.detector.eq("g3w3")].ai_rate.item()
    old_ai = paired_change(table, frozen, OLD_AI_GROUPS)
    genimage = auc.set_index("pair").loc["genimage"]
    unseen = paired_change(table, frozen, UNSEEN_MODELS, "model", table.exam_set.eq("S9"))
    strict = paired_change(table, frozen, UNSEEN_COMPANIES, "model", table.exam_set.eq("S9"))
    drop = {m: {v: balanced_accuracy(table, frozen, m, "clean") - balanced_accuracy(table, frozen, m, v)
                for v in ("jpeg50", "scale384")} for m in MODEL_FILES}
    extra_drop = max(drop["g3w3"][v] - drop["g3w2"][v] for v in ("jpeg50", "scale384"))
    groups = rates[rates.group.isin([*REAL_GROUPS, *OLD_AI_GROUPS, "qwen_clean_ai", "frontier_ai"])]
    unsure = groups.groupby("detector").site_unsure.mean()
    rows = [
        (1, "Qwen testinde YZ yakalama", "fark en az +5", qwen, qwen["change"] >= 5),
        (2, "Sekiz gerçek kaynakta ortalama yanlış alarm", "fark en fazla +1", false_alarm, false_alarm["change"] <= 1),
        (3, "FODB telefonlarında yanlış alarm", "en fazla %3", dict(g3w3=fodb), fodb <= 3),
        (4, "Beş eski kaynakta ortalama YZ yakalama", "kayıp en fazla 2", old_ai, old_ai["change"] >= -2),
        (5, "GenImage resmî test AUC", "kayıp en fazla 0,5", dict(g3w2=genimage.g3w2, g3w3=genimage.g3w3,
                                                                 change=genimage.g3w3 - genimage.g3w2), genimage.g3w3 - genimage.g3w2 >= -.5),
        (6, "Görülmemiş beş üretken modelde yakalama", "G3-W2'den düşük değil", unseen, unseen["change"] >= 0),
        ("6b", "Şirketi hiç görülmemiş üç model (yalnız bilgi)", "", strict, None),
        (7, "JPEG 50 / 384 pikselde ek dengeli doğruluk kaybı", "en fazla 1", dict(change=extra_drop), extra_drop <= 1),
        (8, "Sitedeki kararsız oranı", "fark en fazla +2", dict(g3w2=unsure.g3w2, g3w3=unsure.g3w3, change=unsure.g3w3 - unsure.g3w2),
         unsure.g3w3 - unsure.g3w2 <= 2)]
    return pd.DataFrame([dict(no=no, measure=measure, expected=limit, **values, met=met) for no, measure, limit, values, met in rows])


def by_model(table, frozen, models):
    ai = table[table.y.eq(1) & ~table.exam_set.eq("S2") & ~table.variant.isin(("jpeg50", "scale384"))]
    records = []
    for (exam_set, model), g in ai.groupby(["exam_set", "model"], sort=False):
        if model:
            records.append(dict(exam_set=exam_set, generator=model, n=len(g), **{
                f"{m}_recall": 100 * (g[m] >= frozen[m]["comparison_threshold"]).mean() for m in models}))
    return pd.DataFrame(records)


def degradations(scorers, frozen):
    """GenImage resmî testinin 33 bozulması (kayıtlı özellikler)."""
    y = pd.read_csv(E.MAIN_FEATURES / "clean/test_official/rows.csv", usecols=["label"]).label.to_numpy()
    records = []
    for view in sorted(p.parent.name for p in E.MAIN_FEATURES.glob("g6_*/test_official")):
        X = E.MainFeatures(f"{view}/test_official")
        for name, scorer in scorers.items():
            s = score_all(scorer, X)
            alarms = s >= frozen[name]["comparison_threshold"]
            records.append(dict(view=view, detector=name, auc=100 * roc_auc_score(y, s),
                                recall=100 * alarms[y == 1].mean(), fpr=100 * alarms[y == 0].mean()))
        print("  ", view, flush=True)
    return pd.DataFrame(records)


# --- Denetim ve koşu ---

def check_known_results(table, frozen):
    """G3-W2'nin site kararları 11 Aralık sınavındakiyle aynı çıkmalı."""
    saved = pd.read_csv(REPO / "results/g3w/exam_results.csv").set_index(["set", "group"])
    names = {"own_photos": "kendi 60 fotoğraf", "openfake_imagenet": "imagenet", "fodb": "FODB sınav telefonları",
             "wildaigc_real": "WildAIGC gerçek", "wildaigc_ai": "WildAIGC YZ", "genimage_real": "resmî test gerçek",
             "genimage_ai": "resmî test YZ", "coco": "COCO gerçek"}
    checked = 0
    for (exam_set, group), g in table.groupby(["exam_set", "group"], sort=False):
        variants = g.groupby("variant") if group.startswith("frontier") else [("", g)]
        if group == "cocoai_ai":
            variants = g.groupby("model")
        for variant, rows in variants:
            label = {"frontier_real": f"{variant} gerçek", "frontier_ai": f"{variant} YZ", "cocoai_ai": variant}.get(
                group, names.get(group, group))
            expected = saved.loc[(exam_set, label)]
            s = rows.g3w2
            values = (100 * (s <= frozen["g3w2"]["lower"]).mean(), 100 * (s >= frozen["g3w2"]["upper"]).mean())
            if abs(values[0] - expected.g3w2_real) > .05 or abs(values[1] - expected.g3w2_ai) > .05 or len(rows) != expected.n:
                raise ValueError(f"{exam_set} {label}: {values} ≠ {expected.g3w2_real, expected.g3w2_ai}")
            checked += 1
    print(f"G3-W2'nin {checked} bilinen sonucu yeniden üretildi.", flush=True)


def load_models(names):
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))["models"]
    for name in names:
        if file_hash(MODEL_FILES[name]) != frozen[name]["sha256"]:
            raise ValueError(f"{name} dondurulduktan sonra değişmiş.")
    return frozen, {name: load_ensemble(MODEL_FILES[name], device="cuda") for name in names}


def check_s2(scorer):
    X, y = s2_features()
    saved = pd.read_csv(DATA / "S2_sonuclari/predictions.csv", sep=";")
    difference = np.abs(score_all(scorer, X) - saved.g3w2_score.to_numpy()).max()
    print(f"S2: G3-W2 skorlarının kayıttan en büyük farkı {difference:.4f}", flush=True)
    if len(y) != 118 or difference > .01:
        raise ValueError("S2 görüntü yolu kayıtlı sonucu üretmiyor.")
    return X, y


def dry_run():
    import w3f_train
    frozen, scorers = load_models(["g3w2"])
    table = score_table(old_sets(), scorers)
    check_known_results(table, frozen)
    check_s2(scorers["g3w2"])
    saved, rows = w3f_train.read_clean(REPO / "features/g3w3/w3f/D1", REPO / "results/g3w3/w3f/w3f_dev_original.csv")
    manifest = pd.read_csv(REPO / "results/g3w3/w3d/dataset_M2_D1.csv")
    manifest = manifest[manifest.split.eq("select")].set_index(["pair_id", "y"]).source_path
    sample = rows[rows.split.eq("select")].sample(72, random_state=42)
    paths = pd.DataFrame(dict(path=manifest.loc[list(zip(sample.pair_id, sample.y))].to_numpy()))
    difference = np.abs(qwen_features(paths)[:, 0].astype(np.float32) - saved[sample.index]).max()
    print(f"Qwen görüntü yolu: 72 geliştirme görüntüsünde kayıttan en büyük fark {difference:.4f}")
    if difference > .02:
        raise ValueError("Qwen görüntü yolu kayıtlı özellikleri üretmiyor.")
    table["g3w3"] = table.g3w2          # yalnız tablo kodunu denemek için: iki sütun aynı, fark sıfır çıkmalı
    qwen = pd.concat([part("Q", sample.y.to_numpy(), np.where(sample.y, f"qwen_{v}_ai", f"qwen_{v}_real"), sample.model.to_numpy(),
                           sample.prompt_id.to_numpy(), v).assign(g3w2=score_all(scorers["g3w2"], saved[sample.index]))
                      for v in QWEN_VIEWS])
    qwen["g3w3"] = qwen.g3w2
    both = pd.concat([qwen, table], ignore_index=True)
    frozen["g3w3"] = frozen["g3w2"]
    result = expectations(both, frozen, decision_rates(both, frozen, MODEL_FILES), auc_table(both, MODEL_FILES))
    changes = result.change.dropna()
    assert len(result) == 9 and np.allclose(changes, 0)
    by_model(both, frozen, MODEL_FILES)
    print("Deneme tamam. G3-W3 sınav verisinde puanlanmadı, kilitli Qwen testi açılmadı.")


def git(*command):
    return subprocess.run(["git", "-C", str(REPO), *command], capture_output=True, text=True, check=True).stdout.strip()


def exam(confirm):
    frozen, scorers = load_models(MODEL_FILES)
    if confirm != frozen["g3w3"]["sha256"][:12]:
        raise SystemExit("Sınav için --confirm ile G3-W3 özetinin ilk 12 karakteri gerekli.")
    if git("status", "--porcelain", "--", *MUST_BE_COMMITTED) or git("rev-parse", "HEAD") != git("rev-parse", "origin/main"):
        raise SystemExit("Betik, protokol ve dondurulan eşikler önce commit edilip push'lanmalı.")
    if (OUT / "w3j_expectations.csv").exists():
        raise SystemExit("Sınav daha önce tamamlanmış; ikinci kez koşulmaz.")
    OUT.mkdir(parents=True, exist_ok=True)
    marker, record = OUT / "w3j_run.json", dict(script_sha256=file_hash(Path(__file__)), commit=git("rev-parse", "HEAD"),
                                                models={m: frozen[m]["sha256"] for m in MODEL_FILES})
    if marker.exists():         # yalnız yarıda kalan aynı koşu sürdürülebilir
        started = json.loads(marker.read_text(encoding="utf-8"))
        if started["script_sha256"] != record["script_sha256"] or started["models"] != record["models"]:
            raise SystemExit("Yarıda kalan sınavın betiği veya modeli değişmiş.")
    else:
        marker.write_text(json.dumps(record | dict(started=time.strftime("%Y-%m-%d %H:%M:%S")), indent=2) + "\n", encoding="utf-8")

    rows = pd.read_csv(REPO / "results/g3w3/w3d/dataset_M2_D1.csv")
    rows = rows[rows.split.eq("test")].reset_index(drop=True)
    assert len(rows) == 7200 and rows.y.sum() == 3600 and rows.prompt_id.nunique() == 200 and rows.operation.eq("original").all()
    X = qwen_features(rows, CACHE)
    sets = [(X[:, i], part("Q", rows.y.to_numpy(), np.where(rows.y, f"qwen_{v}_ai", f"qwen_{v}_real"), rows.model.to_numpy(),
                           rows.prompt_id.to_numpy(), v)) for i, v in enumerate(QWEN_VIEWS)]
    for _, rows_part in sets:
        rows_part["content_domain"] = rows.content_domain.to_numpy()
    s2_x, s2_y = check_s2(scorers["g3w2"])
    sets.append((s2_x, part("S2", s2_y, np.where(s2_y, "s2_ai", "s2_real"))))
    table = score_table([*sets, *old_sets()], scorers)
    check_known_results(table[~table.exam_set.isin(("Q", "S2"))], frozen)

    rates, auc = decision_rates(table, frozen, MODEL_FILES), auc_table(table, MODEL_FILES)
    results = dict(rates=rates, auc=auc, generators=by_model(table, frozen, MODEL_FILES),
                   content=table[table.group.eq("qwen_clean_ai")].groupby("content_domain")[list(MODEL_FILES)].agg(
                       lambda s: 100 * (s >= frozen[s.name]["comparison_threshold"]).mean()).reset_index(),
                   expectations=expectations(table, frozen, rates, auc))
    table.to_csv(OUT / "w3j_predictions.csv.gz", index=False, float_format="%.6g", compression=dict(method="gzip", mtime=0))
    for name, frame in results.items():
        frame.to_csv(OUT / f"w3j_{name}.csv", index=False)
        print(f"\n{name}\n{frame.round(2).to_string(index=False)}", flush=True)
    damage = degradations(scorers, frozen)
    damage.to_csv(OUT / "w3j_degradations.csv", index=False)
    print("\nbozulma ortalamaları\n", damage.groupby("detector")[["auc", "recall", "fpr"]].mean().round(2).to_string())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dry_run", "exam"))
    parser.add_argument("--confirm")
    args = parser.parse_args()
    dry_run() if args.mode == "dry_run" else exam(args.confirm)


if __name__ == "__main__":
    main()
