"""G4-W yöntem karşılaştırması, kaynaklar arası seçim (§8.42). İki aşama:

    python -I experiments/g4w/compare_methods.py select   # yalnız eğitim + geliştirme: yöntem seçilir, model dondurulur
    python -I experiments/g4w/compare_methods.py exam     # TEK SEFER: COCOAI (+ S9, S3 yan bilgi)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g4w import train_g4w as G  # noqa: E402, I001
import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from torch import nn  # noqa: E402

from experiments.g3w import common as E  # noqa: E402
from experiments.g4w.families import FAMILIES  # noqa: E402

PARAMS = G.OUT / "params_g4w2.npz"
SETTINGS = G.OUT / "g4w2.json"
SELECTION = G.OUT / "method_selection.csv"
EXAM_RESULTS = G.OUT / "exam_g4w2.csv"
SHARED = ("OpenAI", "Google", "Flux", "Stable Diffusion", "Ideogram", "HiDream", "Qwen")
MIN_GAIN = 2.0                      # LR'yi bu kadar geçmeyen yöntem alınmaz (puan)
TEMPERATURE = 0.05                  # aile merkezi: softmax(benzerlik / T)
BLOCKS = {"all": slice(0, 3072), "L18": slice(0, 1024), "L24": slice(2048, 3072)}
AUG_VIEWS = ("jpeg", "crop_same_scale", "rotate90")
COCOAI_FAMILY = {"dalle3": "OpenAI", "midjourney_v6": "Midjourney", "sd21": "Stable Diffusion",
                 "sd3": "Stable Diffusion", "sdxl": "Stable Diffusion"}
N = len(FAMILIES)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --- Veri: kaynak başına eğitim (birkaç görünüm) ve geliştirme ---

def known(X, rows):
    m = rows.family.notna().values
    return X[m], rows[m].reset_index(drop=True)


def source_data():
    """{"openfake" | "gptrace": {"train": {görünüm: X}, "train_rows", "dev": X, "dev_rows"}}"""
    data = {}
    views = {v: known(*G.ai_rows("openfake_train", v)) for v in AUG_VIEWS}
    data["openfake"] = dict(train={v: x for v, (x, _) in views.items()}, train_rows=views["jpeg"][1])
    data["openfake"]["dev"], data["openfake"]["dev_rows"] = known(*G.ai_rows("openfake_dev", "raw"))
    train, dev = {}, None
    for v in AUG_VIEWS + ("raw",):
        X, rows = G.ai_rows("modern_train", v)
        is_dev = rows.key.map(G.in_dev).values
        if v == "raw":
            dev = known(X[is_dev], rows[is_dev].reset_index(drop=True))
        else:
            train[v] = known(X[~is_dev], rows[~is_dev].reset_index(drop=True))
    data["gptrace"] = dict(train={v: x for v, (x, _) in train.items()}, train_rows=train["jpeg"][1],
                           dev=dev[0], dev_rows=dev[1])
    for name, d in data.items():
        assert all(len(x) == len(d["train_rows"]) for x in d["train"].values())
        print(f"{name}: eğitim {len(d['train_rows'])}, geliştirme {len(d['dev_rows'])}", flush=True)
    return data


def labels(rows):
    return rows.family.map({f: i for i, f in enumerate(FAMILIES)}).values


def standardize(X, mean, scale):
    return (np.asarray(X, np.float32) - mean) / scale


def unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


# --- Yöntemler: fit(görünümler, satırlar, ağırlıklar) ve proba(X) → [n, 10] ---

class Linear:
    def __init__(self, C, block="all", augment=False):
        self.C, self.block, self.augment = C, block, augment

    def fit(self, views, rows, w):
        keys = AUG_VIEWS if self.augment else ("jpeg",)
        X = np.concatenate([views[k][:, BLOCKS[self.block]] for k in keys])
        y, w = np.tile(labels(rows), len(keys)), np.tile(w, len(keys)) / len(keys)
        self.mean, self.scale = X.mean(0), X.std(0) + 1e-6
        lr = LogisticRegression(C=self.C, max_iter=3000, tol=1e-5)
        lr.fit(standardize(X, self.mean, self.scale), y, sample_weight=w)
        self.W = np.zeros((N, X.shape[1]), np.float32)
        self.b = np.full(N, -1e4, np.float32)                       # eğitimde olmayan aile hiç seçilmez
        self.W[lr.classes_], self.b[lr.classes_] = lr.coef_, lr.intercept_
        return self

    def logits(self, X):
        return standardize(np.asarray(X)[:, BLOCKS[self.block]], self.mean, self.scale) @ self.W.T + self.b

    def proba(self, X):
        z = self.logits(X)
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def state(self):
        return dict(W=self.W, b=self.b, mean=self.mean, scale=self.scale)


class MLP:
    SEEDS = (0, 1, 2)

    def __init__(self, epochs, hidden=256, batch=128):
        self.epochs, self.hidden, self.batch = epochs, hidden, batch

    def _net(self, dim):
        return nn.Sequential(nn.Linear(dim, self.hidden), nn.GELU(), nn.Dropout(.3), nn.Linear(self.hidden, N))

    def fit(self, views, rows, w):
        X = views["jpeg"]
        self.mean, self.scale = X.mean(0), X.std(0) + 1e-6
        x = torch.tensor(standardize(X, self.mean, self.scale), device=DEVICE)
        y = torch.tensor(labels(rows), device=DEVICE)
        weight = torch.tensor(w, dtype=torch.float32, device=DEVICE)
        absent = torch.tensor([f not in set(rows.family) for f in FAMILIES], device=DEVICE)
        self.nets = []
        for seed in self.SEEDS:
            torch.manual_seed(seed)
            net = self._net(X.shape[1]).to(DEVICE)
            opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.1)
            steps = max(1, len(X) // self.batch)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps * self.epochs)
            for _ in range(self.epochs):
                order = torch.randperm(len(X), device=DEVICE)
                for i in range(steps):
                    idx = order[i * self.batch:(i + 1) * self.batch]
                    loss = nn.functional.cross_entropy(net(x[idx]), y[idx], reduction="none")
                    loss = (loss * weight[idx]).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    schedule.step()
            self.nets.append(net.eval())
        self.absent = absent
        return self

    @torch.no_grad()
    def proba(self, X):
        x = torch.tensor(standardize(X, self.mean, self.scale), device=DEVICE)
        p = []
        for net in self.nets:
            z = net(x).masked_fill(self.absent, -1e4)
            p.append(torch.softmax(z, 1))
        return torch.stack(p).mean(0).cpu().numpy()

    def state(self):
        out = dict(mean=self.mean, scale=self.scale, absent=self.absent.cpu().numpy())
        for i, net in enumerate(self.nets):
            out |= {f"net{i}_{k}": v.cpu().numpy() for k, v in net.state_dict().items()}
        return out


class Centroid:
    def fit(self, views, rows, w):
        X = views["jpeg"]
        self.mean, self.scale = X.mean(0), X.std(0) + 1e-6
        Z = unit(standardize(X, self.mean, self.scale))
        version = rows.model.str.lower().str.strip().values
        self.C = np.zeros((N, X.shape[1]), np.float32)
        self.present = np.zeros(N, bool)
        for i, f in enumerate(FAMILIES):
            m = (rows.family == f).values
            if m.any():
                means = [Z[m & (version == v)].mean(0) for v in np.unique(version[m])]
                self.C[i], self.present[i] = np.mean(means, 0), True
        self.C = unit(self.C)
        return self

    def proba(self, X):
        s = unit(standardize(X, self.mean, self.scale)) @ self.C.T / TEMPERATURE
        s[:, ~self.present] = -1e4
        s = np.exp(s - s.max(1, keepdims=True))
        return s / s.sum(1, keepdims=True)

    def state(self):
        return dict(C=self.C, present=self.present, mean=self.mean, scale=self.scale)


class Knn:
    def __init__(self, k):
        self.k = k

    def fit(self, views, rows, w):
        X = views["jpeg"]
        self.mean, self.scale = X.mean(0), X.std(0) + 1e-6
        self.Z = unit(standardize(X, self.mean, self.scale)).astype(np.float32)
        self.y, self.w = labels(rows), np.asarray(w, np.float32)
        return self

    def proba(self, X):
        out = np.zeros((len(X), N), np.float32)
        for i in range(0, len(X), 2048):
            s = unit(standardize(X[i:i + 2048], self.mean, self.scale)) @ self.Z.T
            top = np.argpartition(-s, self.k, 1)[:, :self.k]
            for j in range(self.k):
                np.add.at(out[i:i + 2048], (np.arange(len(top)), self.y[top[:, j]]), self.w[top[:, j]])
        return out / out.sum(1, keepdims=True)

    def state(self):
        return dict(Z=self.Z.astype(np.float16), y=self.y, w=self.w, mean=self.mean, scale=self.scale, k=self.k)


CANDIDATES = (
    [("LR", f"C={c}", lambda c=c: Linear(c)) for c in (0.001, 0.01, 0.1, 1.0)]
    + [("LR L18", f"C={c}", lambda c=c: Linear(c, "L18")) for c in (0.001, 0.01, 0.1, 1.0)]
    + [("LR L24", f"C={c}", lambda c=c: Linear(c, "L24")) for c in (0.001, 0.01, 0.1, 1.0)]
    + [("LR + artırma", f"C={c}", lambda c=c: Linear(c, augment=True)) for c in (0.001, 0.01, 0.1, 1.0)]
    + [("MLP", f"tur={e}", lambda e=e: MLP(e)) for e in (4, 8)]
    + [("aile merkezi", "-", Centroid)]
    + [("kNN", f"k={k}", lambda k=k: Knn(k)) for k in (10, 50)]
)


def balanced(proba, rows, families=SHARED):
    pred = np.array(FAMILIES, dtype=object)[proba.argmax(1)]
    rec = [100 * float((pred[(rows.family == f).values] == f).mean()) for f in families if (rows.family == f).any()]
    return float(np.mean(rec))


def select():
    if PARAMS.exists() or SETTINGS.exists():
        sys.exit("G4-W2 seçimi zaten yapıldı; yeniden koşulmaz.")
    data = source_data()
    folds = (("openfake", "gptrace"), ("gptrace", "openfake"))
    table = []
    for method, setting, make in CANDIDATES:
        scores = []
        for train, test in folds:
            d, t = data[train], data[test]
            model = make().fit(d["train"], d["train_rows"], G.weights(d["train_rows"], "W"))
            scores.append(balanced(model.proba(t["dev"]), t["dev_rows"]))
        table.append(dict(method=method, setting=setting, fold_a=scores[0], fold_b=scores[1], K=np.mean(scores)))
        print(f"   {method:<14} {setting:<8} A {scores[0]:5.1f}  B {scores[1]:5.1f}  K {np.mean(scores):5.1f}", flush=True)
    table = pd.DataFrame(table)
    table.to_csv(SELECTION, index=False)
    best = table.loc[table.groupby("method").K.idxmax()].sort_values("K", ascending=False)
    print("\nyöntem başına en iyi ayar:\n" + best.to_string(index=False))
    lr_k = float(best[best.method == "LR"].K.iloc[0])
    winner = best.iloc[0]
    keep_g4w = winner.method == "LR" or winner.K - lr_k < MIN_GAIN
    settings = dict(lr_K=lr_k, winner=winner.method, winner_setting=winner.setting, winner_K=float(winner.K),
                    L18_K=float(best[best.method == "LR L18"].K.iloc[0]),
                    L24_K=float(best[best.method == "LR L24"].K.iloc[0]), keep_g4w=bool(keep_g4w))
    if keep_g4w:
        print(f"\nkazanan {winner.method} ({winner.K:.1f}); LR {lr_k:.1f}; fark < {MIN_GAIN} ya da LR → G4-W kalır")
        SETTINGS.write_text(json.dumps(settings, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    make = next(m for name, s, m in CANDIDATES if name == winner.method and s == winner.setting)
    rows = pd.concat([data[s]["train_rows"] for s in data], ignore_index=True)
    views = {v: np.concatenate([data[s]["train"][v] for s in data]) for v in AUG_VIEWS}
    model = make().fit(views, rows, G.weights(rows, "W"))
    dev_rows = pd.concat([data[s]["dev_rows"] for s in data], ignore_index=True)
    dev_X = np.concatenate([data[s]["dev"] for s in data])
    p = model.proba(dev_X)
    threshold = float(np.quantile(p.max(1), 1 - G.ANSWER_SHARE))
    in_source = balanced(p, dev_rows, FAMILIES)
    np.savez(PARAMS, method=winner.method, setting=winner.setting, families=np.array(FAMILIES), **model.state())
    PARAMS.chmod(0o444)
    settings |= dict(threshold=threshold, in_source_dev_balanced=in_source, sha256=G.sha256(PARAMS))
    SETTINGS.write_text(json.dumps(settings, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nseçilen {winner.method} {winner.setting}: K {winner.K:.1f} (LR {lr_k:.1f}); aynı kaynakta dengeli "
          f"{in_source:.1f}; eşik {threshold:.4f}; donduruldu {PARAMS.name} SHA256 {settings['sha256'][:16]}…")


def load_frozen():
    """(sınıflandırıcı, eşik, ad): G4-W2 varsa o, yoksa G4-W."""
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    if settings["keep_g4w"]:
        model, threshold = G.load_frozen()
        return model, threshold, "G4-W"
    assert G.sha256(PARAMS) == settings["sha256"], "params_g4w2.npz değişmiş"
    z = np.load(PARAMS)
    method = str(z["method"])
    if method.startswith("LR"):
        block = {"LR L18": "L18", "LR L24": "L24"}.get(method, "all")
        model = Linear(0, block)
        model.W, model.b, model.mean, model.scale = z["W"], z["b"], z["mean"], z["scale"]
    elif method == "MLP":
        model = MLP(0)
        model.mean, model.scale = z["mean"], z["scale"]
        model.absent = torch.tensor(z["absent"], device=DEVICE)
        model.nets = []
        for i in range(len(MLP.SEEDS)):
            state = {k.removeprefix(f"net{i}_"): torch.tensor(z[k]) for k in z.files if k.startswith(f"net{i}_")}
            net = model._net(state["0.weight"].shape[1])
            net.load_state_dict(state)
            model.nets.append(net.to(DEVICE).eval())
    elif method == "aile merkezi":
        model = Centroid()
        model.C, model.present, model.mean, model.scale = z["C"], z["present"], z["mean"], z["scale"]
    else:
        model = Knn(int(z["k"]))
        model.Z, model.y, model.w = z["Z"].astype(np.float32), z["y"], z["w"]
        model.mean, model.scale = z["mean"], z["scale"]
    return model, settings["threshold"], f"G4-W2 ({method} {z['setting']})"


def cocoai(model, threshold, name, out):
    rows = pd.read_csv(E.MAIN_FEATURES / "clean" / "cocoai_test" / "rows.csv")
    ai = np.flatnonzero((rows.label == 1).values)
    X = np.asarray(E.MainFeatures("clean/cocoai_test")[ai], np.float32)
    rows = rows.iloc[ai].reset_index(drop=True)
    rows = rows.assign(family=rows.generator.map(COCOAI_FAMILY), model=rows.generator)
    pred, _ = G.predict(model, X, threshold)
    print(f"\nCOCOAI, {name}")
    result = out.known("COCOAI", f"{name} bilinen aileler", pred, rows)
    out.per_model("COCOAI", pred, rows)
    answered = pred != G.UNKNOWN
    accuracy = 100 * float((pred[answered] == rows.family.values[answered]).mean())
    mj = 100 * float((pred[(rows.generator == "midjourney_v6").values] == "Midjourney").mean())
    return result, accuracy, mj


def exam():
    if EXAM_RESULTS.exists():
        sys.exit(f"{EXAM_RESULTS} zaten var; sınav tek seferdir.")
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    out = G.Report()
    g4w, g4w_threshold = G.load_frozen()
    base = cocoai(g4w, g4w_threshold, "G4-W", out)
    model, threshold, name = load_frozen()
    chosen = base if name == "G4-W" else cocoai(model, threshold, name, out)
    s9 = None
    if name != "G4-W":
        print(f"\nS9 ve S3, {name} (İKİNCİ KULLANIM; yan bilgi)")
        X, rows = G.ai_rows("frontier_test", "raw")
        pred, _ = G.predict(model, X, threshold)
        for variant in ("original", "whatsapp"):
            v = ((rows.source == variant) & rows.family.notna()).values
            r = out.known("S9 (2.)", f"{variant} bilinen aileler", pred[v], rows[v].reset_index(drop=True))
            s9 = r if variant == "original" else s9
        u = ((rows.source == "original") & rows.family.isna()).values
        out.unknown("S9 (2.)", "original bilinmeyen aileler", pred[u], rows[u])
        X, rows = G.ai_rows("openfake_test", "upright")
        still = (rows.type != "video").values & ~rows.model.isin(G.VIDEO_MODELS).values & rows.family.notna().values
        pred, _ = G.predict(model, X[still], threshold)
        r = rows[still].reset_index(drop=True)
        out.known("S3 (2.)", "bilinen aileler", pred, r)
        out.per_model("S3 (2.)", pred, r)
    else:
        s9 = 38.8           # §8.41, aynı model
    print("\nBeklentiler (§8.42)")
    checks = [
        ("k1 LR'nin K'si ≤ 55", settings["lr_K"] <= 55, f"{settings['lr_K']:.1f}"),
        ("k2 bir yöntem LR'yi K'de ≥ 3 geçer", settings["winner_K"] - settings["lr_K"] >= 3,
         f"{settings['winner']} {settings['winner_K'] - settings['lr_K']:+.1f}"),
        ("k3 L18 > L24", settings["L18_K"] > settings["L24_K"], f"{settings['L18_K']:.1f} / {settings['L24_K']:.1f}"),
        ("k4 seçilen COCOAI dengeli ≥ 60", chosen[0] >= 60, f"{chosen[0]:.1f}"),
        ("k5 COCOAI Midjourney v6 ≥ 40", chosen[2] >= 40, f"{chosen[2]:.1f}"),
        ("k6 seçilen − G4-W COCOAI ≥ 5", chosen[0] - base[0] >= 5, f"{chosen[0] - base[0]:+.1f}"),
    ]
    for label, ok, value in checks:
        print(f"   {label}: {'tuttu' if ok else 'TUTMADI'} ({value})")
        out.add("expectations", label, held=bool(ok), value=value)
    show = chosen[0] >= 70 and chosen[1] >= 80 and s9 >= 50
    print(f"\nSite kuralı: COCOAI dengeli {chosen[0]:.1f} (≥ 70), cevaplananlarda doğru {chosen[1]:.1f} (≥ 80), "
          f"S9 {s9:.1f} (≥ 50) → {'satır gösterilir' if show else 'SATIR KALDIRILIR'}")
    out.add("site", "show closest tool", show=bool(show))
    pd.DataFrame(out.rows).to_csv(EXAM_RESULTS, index=False)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"select": select, "exam": exam}[sys.argv[1]]()
