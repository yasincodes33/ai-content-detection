"""G4-W: güncel üretken model ailelerini tanıma (§8.41). İki aşama:

    python -I experiments/g4w/train_g4w.py dev      # yalnız eğitim + geliştirme: kol, C ve eşik seçilir, model dondurulur
    python -I experiments/g4w/train_g4w.py exam     # TEK SEFER: S9 ve S3 (donmuş modelle)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001
import hashlib  # noqa: E402
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from experiments.g4w.families import FAMILIES, SEEN_VERSIONS, VIDEO_MODELS, family_of  # noqa: E402

OUT = E.RESULTS.parent / "g4w"
PARAMS = OUT / "params_g4w.npz"
SETTINGS = OUT / "g4w.json"
EXAM_RESULTS = OUT / "exam_g4w.csv"
C_GRID = (0.001, 0.01, 0.1)
DEV_SHARE = 0.15                 # GPTtrace satırlarının geliştirmeye ayrılan payı
ANSWER_SHARE = 0.90              # geliştirmede bilinen ailelerin bu kadarına cevap verilir
SAME_ARM_MARGIN = 1.0            # kollar arasında bundan küçük farkta W alınır (puan)
UNKNOWN = "unknown"


def view_index(name, view):
    return json.loads((E.FEATURES / f"{name}.json").read_text(encoding="utf-8"))["views"].index(view)


def ai_rows(name, view):
    """Kümenin YZ satırları + özellikleri (float32) + aile sütunu."""
    X, _, rows = E.load_set(name)
    keep = (rows.y == 1).values & (rows.model != E.BROKEN_MODEL).values
    excluded = set(json.loads((E.RESULTS / "excluded_keys_g3w2.json").read_text(encoding="utf-8")))
    keep &= ~rows.key.isin(excluded).values
    idx = np.flatnonzero(keep)
    rows = rows.iloc[idx].reset_index(drop=True).assign(family=lambda d: d.model.map(family_of))
    return np.asarray(X[idx, view_index(name, view)], np.float32), rows


def in_dev(key) -> bool:
    return int(hashlib.sha256(str(key).encode()).hexdigest()[:8], 16) / 16 ** 8 < DEV_SHARE


def load_training():
    """(eğitim X, satırlar), (geliştirme X, satırlar); yalnız bilinen aileler."""
    parts_train, parts_dev = [], []
    X, rows = ai_rows("openfake_train", "jpeg")
    parts_train.append((X, rows))
    parts_dev.append(ai_rows("openfake_dev", "raw"))
    for view, target in (("jpeg", parts_train), ("raw", parts_dev)):
        X, rows = ai_rows("modern_train", view)
        dev = rows.key.map(in_dev).values
        m = dev if target is parts_dev else ~dev
        target.append((X[m], rows[m].reset_index(drop=True)))

    def join(parts):
        X = np.concatenate([p[0] for p in parts])
        rows = pd.concat([p[1] for p in parts], ignore_index=True)
        known = rows.family.notna().values
        return X[known], rows[known].reset_index(drop=True)
    return join(parts_train), join(parts_dev)


def weights(rows, arm):
    """U: her görüntü 1. W: her ailenin toplamı eşit, aile içinde her model sürümü eşit. Ortalama 1."""
    if arm == "U":
        return np.ones(len(rows))
    version = rows.model.str.lower().str.strip()
    per_version = version.map(version.value_counts())
    versions_in_family = rows.family.map(rows.assign(v=version).groupby("family").v.nunique())
    w = 1.0 / (per_version * versions_in_family).values
    return w * len(w) / w.sum()


class Classifier:
    """Standartlaştırma + çok terimli LR (G4 ile aynı yöntem)."""

    def __init__(self, W=None, b=None, mean=None, scale=None):
        self.W, self.b, self.mean, self.scale = W, b, mean, scale

    def fit(self, X, y, w, C):
        self.mean, self.scale = X.mean(0), X.std(0) + 1e-6
        lr = LogisticRegression(C=C, max_iter=3000, tol=1e-5)
        lr.fit((X - self.mean) / self.scale, y, sample_weight=w)
        assert list(lr.classes_) == list(range(len(FAMILIES)))
        self.W, self.b = lr.coef_.astype(np.float32), lr.intercept_.astype(np.float32)
        return self

    def proba(self, X):
        z = ((np.asarray(X, np.float32) - self.mean) / self.scale) @ self.W.T + self.b
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)


def labels(rows):
    return rows.family.map({f: i for i, f in enumerate(FAMILIES)}).values


def recalls(pred, rows):
    """Aile başına yakalama (%); pred aile adı ya da "unknown"."""
    return {f: 100 * float((pred[(rows.family == f).values] == f).mean())
            for f in FAMILIES if (rows.family == f).any()}


def predict(model, X, threshold=None):
    p = model.proba(X)
    names = np.array(FAMILIES, dtype=object)[p.argmax(1)]
    if threshold is not None:
        names = np.where(p.max(1) >= threshold, names, UNKNOWN)
    return names, p.max(1)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dev():
    if PARAMS.exists():
        sys.exit(f"{PARAMS} zaten var; G4-W donduruldu, yeniden eğitilmez.")
    OUT.mkdir(parents=True, exist_ok=True)
    (Xt, rt), (Xd, rd) = load_training()
    print("eğitim:", len(rt), dict(rt.family.value_counts()))
    print("geliştirme:", len(rd), dict(rd.family.value_counts()), flush=True)
    smallest = list(rt.family.value_counts().index[-3:])
    yt = labels(rt)
    table, models = [], {}
    for arm in ("U", "W"):
        for C in C_GRID:
            model = Classifier().fit(Xt, yt, weights(rt, arm), C)
            pred, _ = predict(model, Xd)
            rec = recalls(pred, rd)
            table.append(dict(arm=arm, C=C, balanced=np.mean(list(rec.values())),
                              accuracy=100 * float((pred == rd.family.values).mean()), **rec))
            models[arm, C] = model
            print(f"   {arm} C={C}: dengeli {table[-1]['balanced']:.2f}, toplam {table[-1]['accuracy']:.2f}", flush=True)
    table = pd.DataFrame(table)
    table.to_csv(OUT / "dev_arms.csv", index=False)
    best = {arm: table[table.arm == arm].sort_values("balanced").iloc[-1] for arm in ("U", "W")}
    arm = "W" if best["W"].balanced > best["U"].balanced - SAME_ARM_MARGIN else "U"
    chosen = best[arm]
    model = models[arm, chosen.C]
    _, top = predict(model, Xd)
    threshold = float(np.quantile(top, 1 - ANSWER_SHARE))
    gain = float(np.mean([best["W"][f] - best["U"][f] for f in smallest]))
    print(f"\nseçilen kol {arm}, C {chosen.C}; dengeli doğruluk {chosen.balanced:.2f}; eşik {threshold:.4f}")
    print(f"en az görüntülü üç aile {smallest}: W − U yakalama farkı ortalaması {gain:+.2f}")
    print(pd.crosstab(rd.family, predict(model, Xd)[0], rownames=["gerçek aile"], colnames=["tahmin"]).to_string())
    np.savez(PARAMS, W=model.W, b=model.b, mean=model.mean.astype(np.float32),
             scale=model.scale.astype(np.float32), families=np.array(FAMILIES))
    PARAMS.chmod(0o444)
    SETTINGS.write_text(json.dumps(dict(
        arm=arm, C=float(chosen.C), threshold=threshold, answer_share=ANSWER_SHARE, families=FAMILIES,
        dev_balanced=float(chosen.balanced), smallest=smallest, smallest_gain_w_minus_u=gain,
        n_train=int(len(rt)), n_dev=int(len(rd)), sha256=sha256(PARAMS)), ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"donduruldu: {PARAMS.name} SHA256 {sha256(PARAMS)[:16]}…")


def load_frozen():
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    assert sha256(PARAMS) == settings["sha256"], "params_g4w.npz değişmiş"
    p = np.load(PARAMS)
    assert tuple(p["families"]) == tuple(FAMILIES)
    return Classifier(p["W"], p["b"], p["mean"], p["scale"]), settings["threshold"]


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


class Report:
    def __init__(self):
        self.rows = []

    def add(self, exam_set, group, **values):
        self.rows.append(dict(set=exam_set, group=group, **values))

    def known(self, exam_set, title, pred, rows):
        """Bilinen aileler: dengeli doğruluk (bilinmeyen = yanlış) ve cevap verilenlerde doğruluk."""
        if not len(rows):
            return None
        rec = recalls(pred, rows)
        answered = pred != UNKNOWN
        acc = 100 * float((pred[answered] == rows.family.values[answered]).mean()) if answered.any() else float("nan")
        balanced = float(np.mean(list(rec.values())))
        print(f"   {title:<42} n {len(rows):>4} | dengeli {balanced:5.1f} ({len(rec)} aile) | "
              f"cevap %{100 * answered.mean():5.1f}, cevaplananlarda doğru %{acc:5.1f}")
        self.add(exam_set, title, n=len(rows), balanced=balanced, answered=100 * answered.mean(),
                 answered_accuracy=acc, families=len(rec))
        return balanced

    def per_model(self, exam_set, pred, rows):
        for model, m in rows.groupby("model").groups.items():
            m = rows.index.isin(m)
            k, n = int((pred[m] == rows.family.values[m]).sum()), int(m.sum())
            low, high = wilson(k, n)
            top = pd.Series(pred[m]).value_counts()
            print(f"      {model:<34} → {rows.family.values[m][0]:<16} n {n:>3} | yakalama %{100 * k / n:5.1f} "
                  f"[{low:.1f}; {high:.1f}] | en çok: {top.index[0]} {100 * top.iloc[0] / n:.0f}%")
            self.add(exam_set, f"model {model}", n=n, recall=100 * k / n, low=low, high=high, top=top.index[0])

    def unknown(self, exam_set, title, pred, rows):
        if not len(rows):
            return None
        k, n = int((pred == UNKNOWN).sum()), len(rows)
        low, high = wilson(k, n)
        top = pd.Series(pred[pred != UNKNOWN]).value_counts().head(3)
        guesses = ", ".join(f"{f} {100 * c / n:.0f}%" for f, c in top.items())
        print(f"   {title:<42} n {n:>4} | \"bilinmeyen\" %{100 * k / n:5.1f} [{low:.1f}; {high:.1f}]"
              f" | tahminler: {guesses}")
        self.add(exam_set, title, n=n, unknown=100 * k / n, low=low, high=high)
        return 100 * k / n


def exam():
    if EXAM_RESULTS.exists():
        sys.exit(f"{EXAM_RESULTS} zaten var; G4-W sınavı tek seferdir.")
    model, threshold = load_frozen()
    out = Report()
    result = {}
    print(f"eşik {threshold:.4f}\n\nS9 (frontier)")
    X, rows = ai_rows("frontier_test", "raw")
    pred, _ = predict(model, X, threshold)
    known, unknown = rows.family.notna().values, rows.family.isna().values
    seen = rows.model.isin(SEEN_VERSIONS).values
    for variant in ("original", "whatsapp", "instagram", "reshared"):
        v = (rows.source == variant).values
        print(f"  {variant}")
        r = rows[v & known].reset_index(drop=True)
        result["S9", variant] = out.known("S9", f"{variant} bilinen aileler", pred[v & known], r)
        result["S9 new", variant] = out.known("S9", f"{variant} yeni sürümler", pred[v & known & ~seen],
                                              rows[v & known & ~seen].reset_index(drop=True))
        k = v & known & seen
        result["S9 seen", variant] = 100 * float((pred[k] == rows.family.values[k]).mean())
        title = f"{variant} sürümü eğitimde olanlar (yakalama)"
        print(f"   {title:<42} n {k.sum():>4} | %{result['S9 seen', variant]:5.1f}")
        out.add("S9", f"{variant} seen versions recall", n=int(k.sum()), recall=result["S9 seen", variant])
        result["S9 unknown", variant] = out.unknown("S9", f"{variant} bilinmeyen aileler", pred[v & unknown],
                                                    rows[v & unknown])
        if variant == "original":
            out.per_model("S9", pred[v & known], rows[v & known].reset_index(drop=True))
            u = rows[v & unknown].reset_index(drop=True)
            for name, m in u.groupby("model").groups.items():
                out.unknown("S9", f"   {name}", pred[v & unknown][u.index.isin(m)], u.loc[m])

    print("\nS3 (OpenFake test, video hariç)")
    X, rows = ai_rows("openfake_test", "upright")
    still = (rows.type != "video").values & ~rows.model.isin(VIDEO_MODELS).values
    X, rows = X[still], rows[still].reset_index(drop=True)
    pred, _ = predict(model, X, threshold)
    known = rows.family.notna().values
    result["S3"] = out.known("S3", "bilinen aileler", pred[known], rows[known].reset_index(drop=True))
    out.per_model("S3", pred[known], rows[known].reset_index(drop=True))
    result["S3 unknown"] = out.unknown("S3", "bilinmeyen aileler", pred[~known], rows[~known])
    mj = (rows.model == "midjourney-7").values
    result["S3 midjourney-7"] = 100 * float((pred[mj] == "Midjourney").mean())

    print("\nBeklentiler (§8.41)")
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    social = [result["S9", "original"] - result["S9", v] for v in ("whatsapp", "instagram", "reshared")]
    checks = [
        ("g1 geliştirmede dengeli ≥ 80", settings["dev_balanced"] >= 80, f"{settings['dev_balanced']:.1f}"),
        ("g2 küçük ailelerde W − U ≥ 5", settings["smallest_gain_w_minus_u"] >= 5,
         f"{settings['smallest_gain_w_minus_u']:+.1f}"),
        ("g3 S9 yeni sürümler dengeli ≥ 50", result["S9 new", "original"] >= 50, f"{result['S9 new', 'original']:.1f}"),
        ("g4 S9 eğitimdeki sürümler ≥ 80", result["S9 seen", "original"] >= 80, f"{result['S9 seen', 'original']:.1f}"),
        ("g5 bilinmeyen ailelere \"bilinmeyen\" ≥ 30 (S9 / S3)",
         result["S9 unknown", "original"] >= 30 and result["S3 unknown"] >= 30,
         f"{result['S9 unknown', 'original']:.1f} / {result['S3 unknown']:.1f}"),
        ("g6 sosyal kopyalarda kayıp ≤ 5", max(social) <= 5, " / ".join(f"{s:+.1f}" for s in social)),
        ("g7 S3 midjourney-7 ≥ 50", result["S3 midjourney-7"] >= 50, f"{result['S3 midjourney-7']:.1f}"),
    ]
    for name, ok, value in checks:
        print(f"   {name}: {'tuttu' if ok else 'TUTMADI'} ({value})")
        out.add("expectations", name, held=bool(ok), value=value)
    pd.DataFrame(out.rows).to_csv(EXAM_RESULTS, index=False)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"dev": dev, "exam": exam}[sys.argv[1]]()
