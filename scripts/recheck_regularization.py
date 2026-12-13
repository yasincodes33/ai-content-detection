"""C seçimi kontrolü (§8.22a; yalnız val, resmî test kullanılmaz).

Eski tarama (sklearn varsayılanı tol = 1e-4, artan C + warm start) bazı C'leri hiç eğitmeden geçiyordu ve çözücü
dibe varmadan duruyordu. Bu betik her nihai modelin C taramasını düzeltilmiş fit_head ile (sıkı tol, 0 adımda
sıfırdan yeniden eğitim) aynı veride, aynı ızgara ve aynı seçim kuralıyla yineler ve eski modelle val'de karşılaştırır.

Kullanım (depo kökünden; her grup modellerin eğitildiği ortamda):
  anaconda (sklearn 1.6.1):  python scripts/recheck_regularization.py g1 [g1_ana_jpeg ...]
  Python 3.14 (sklearn 1.8.0): python scripts/recheck_regularization.py g2g3 [g3 g2_adm ...]
  Model adı verilmezse gruptaki bütün modeller.
Çıktı: results/c_kontrol/<model>.json (tarama, seçim, karşılaştırma) ve <model>.npz (yeni model, val skorları).
Biten modeller atlanır; yarıda kalırsa yeniden çalıştırmak yeterli. Eski sonuç dosyalarına dokunulmaz.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.config import load_config  # noqa: E402
from src.eval.metrics import GEN_ORDER  # noqa: E402
from src.features.extract import feature_dir, load_features  # noqa: E402
from src.models.linear import TOL, fit_head  # noqa: E402

BACKBONE, PREP, KEY, TNR = "dinov3_l16", "rc256", "L18_avg+L23_avg+L24_avg", 0.95
RESULTS = load_config()["paths"]["results"]
SPL, OUT = ROOT / "configs" / "splits", RESULTS / "c_kontrol"


def feats16(view, splits, paths):
    Xs, ps = [], []
    for s in splits:
        X, r = load_features(feature_dir(BACKBONE, PREP, view, s), KEY.split("+"))
        Xs.append(np.concatenate([np.asarray(X[a]) for a in KEY.split("+")], axis=1))
        ps.append(r.path)
    assert pd.concat(ps, ignore_index=True).equals(paths.reset_index(drop=True)), f"{view}/{splits}: satır sırası"
    return np.concatenate(Xs)


def q96_matched(t):
    """18_g1 G1-A ile aynı: sahteler + Q96 4:4:4 gerçekler, her ImageNet sınıfında gerçek = sahte (en küçük u'lular)."""
    t = t[(t.label == 1) | ~t.k6_jpeg_profile_mismatch.astype(bool)].sort_values("u")
    k = t.groupby(["imagenet_class", "cls"]).size().unstack(fill_value=0).min(axis=1)
    t = t.assign(_r=t.groupby(["imagenet_class", "cls"]).cumcount())
    return np.sort(t[t._r < t.imagenet_class.map(k)].index.to_numpy())


def runs_g1():
    """(ad, X_fit, y_fit, X_dev, y_dev, eski klasör). C ölçütü: SD1.4 val (q96'da Q96 alt kümesi)."""
    man = pd.read_csv(SPL / "v2_g1.csv", low_memory=False)
    M = {s: man[man.split == s].reset_index(drop=True) for s in ("train_sd14", "val_sd14")}
    idx = {"ana": {s: np.arange(len(M[s])) for s in M}, "q96": {s: q96_matched(M[s]) for s in M}}
    assert len(idx["q96"]["train_sd14"]) == 2 * 92_559
    X_val = feats16("clean", ["val_sd14"], M["val_sd14"].path)
    y_tr, y_val = M["train_sd14"].label.values, M["val_sd14"].label.values
    for view, tag in (("clean", "temiz"), ("jpeg_only", "jpeg")):
        X_tr = feats16(view, ["train_sd14"], M["train_sd14"].path)
        for var in ("ana", "q96"):
            it, iv = idx[var]["train_sd14"], idx[var]["val_sd14"]
            yield f"g1_{var}_{tag}", X_tr[it], y_tr[it], X_val[iv], y_val[iv], RESULTS / "g1", f"{var}_{tag}", iv
        del X_tr


def runs_g2g3():
    """22_g2_g3 G2/G3-A ile aynı veri. C ölçütü: eğitimdeki üretken modellerin temiz val'i."""
    g1 = pd.read_csv(SPL / "v2_g1.csv", low_memory=False)
    tr = pd.read_csv(SPL / "v2_g2.csv", low_memory=False)
    val = pd.concat([g1[g1.split == "val_sd14"], pd.read_csv(SPL / "v2_val.csv", low_memory=False)], ignore_index=True)
    X_tr = feats16("jpeg_only", ["train_v2"], tr.path)
    X_val = feats16("clean", ["val_sd14", "val_v2"], val.path)
    y_tr, g_tr, y_val, g_val = tr.label.values, tr.generator.values, val.label.values, val.generator.values
    for name, held in [("g3", None)] + [(f"g2_{g}", g) for g in GEN_ORDER]:
        it, iv = np.flatnonzero(g_tr != held), np.flatnonzero(g_val != held)
        yield name, X_tr[it], y_tr[it], X_val[iv], y_val[iv], RESULTS / "g2_g3", name, iv


def summary(y, s, thr):
    return {"auc": float(roc_auc_score(y, s)), "real_acc@thr": float(np.mean(s[y == 0] < thr)),
            "fake_acc@thr": float(np.mean(s[y == 1] >= thr)), "real_acc@0": float(np.mean(s[y == 0] < 0)),
            "fake_acc@0": float(np.mean(s[y == 1] >= 0)), "thr": float(thr)}


def main(group, only=()):
    OUT.mkdir(parents=True, exist_ok=True)
    gen = runs_g1() if group == "g1" else runs_g2g3()
    for name, Xf, yf, Xd, yd, old_dir, old_name, iv in gen:
        if only and name not in only:
            continue
        if (OUT / f"{name}.json").exists():
            print(f"{name}: kayıtlı, atlandı", flush=True)
            continue
        t0 = time.time()
        old = json.loads((old_dir / f"model_{old_name}.json").read_text(encoding="utf-8"))
        s_old = np.load(old_dir / f"scores_{old_name}.npz")["val"][iv].astype(np.float64)
        h = fit_head(Xf, yf, Xd, yd)
        s_new = h.score(Xd)
        thr_new = float(np.quantile(s_new[yd == 0], TNR))
        c_new, c_old = h.lr.coef_[0], np.load(old_dir / f"params_{old_name}.npz")["coef"]
        rec = {
            "model": name, "sklearn": sklearn.__version__, "tol": TOL, "n_fit": int(len(yf)), "n_dev": int(len(yd)),
            "old": {"C": old["C"], **summary(yd, s_old, old["threshold"]),
                    "zero_iter_C": [s["C"] for s in old["sweep"] if s["iter"] == 0]},
            "new": {"C": float(h.C), **summary(yd, s_new, thr_new), "final_iter": int(h.lr.n_iter_[0])},
            "compare": {"same_C": bool(np.isclose(h.C, old["C"], rtol=1e-6)),
                        "score_corr": float(np.corrcoef(s_old, s_new)[0, 1]),
                        "coef_cos": float(c_new @ c_old / np.linalg.norm(c_new) / np.linalg.norm(c_old)),
                        "coef_norm_ratio": float(np.linalg.norm(c_new) / np.linalg.norm(c_old)),
                        "flip@0": int(np.sum((s_old >= 0) != (s_new >= 0))),
                        "flip@thr": int(np.sum((s_old >= old["threshold"]) != (s_new >= thr_new)))},
            "sweep_old": old["sweep"], "sweep_new": h.sweep.to_dict("records"), "minutes": (time.time() - t0) / 60,
        }
        w = h.lr.coef_[0] / h.scaler.scale_
        np.savez(OUT / f"{name}.npz", w=w, b=h.lr.intercept_[0] - (h.scaler.mean_ * w).sum(),
                 scaler_mean=h.scaler.mean_, scaler_scale=h.scaler.scale_, coef=h.lr.coef_[0],
                 intercept=h.lr.intercept_[0], C=h.C, threshold=thr_new, val_dev=s_new.astype(np.float32))
        (OUT / f"{name}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        o, n, c = rec["old"], rec["new"], rec["compare"]
        print(f"{name:16s} C {o['C']:.4g} → {n['C']:.4g} · dev AUC {o['auc'] * 100:.5f} → {n['auc'] * 100:.5f} · "
              f"korelasyon {c['score_corr']:.6f} · değişen karar @0 {c['flip@0']} @eşik {c['flip@thr']} · "
              f"{rec['minutes']:.1f} dk", flush=True)
        del h, Xf, Xd


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
