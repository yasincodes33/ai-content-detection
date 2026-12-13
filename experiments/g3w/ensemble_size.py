"""Topluluktaki ağ sayısı 1…10 (§8.48): kayıtlı 5 ağ + aynı tarifle eğitilen 5 yeni ağ; yalnız geliştirme verisi.

Donmuş model (params_g3w2.npz) değişmez; yeni ağlar ayrı dosyaya yazılır.

    python -I experiments/g3w/ensemble_size.py
Çıktı: results/g3w/ensemble_size/ (extra_nets.npz, subsets.csv, stability.csv, summary.json)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.g3w import common as E  # noqa: E402, I001
import itertools  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from experiments.g3w.train_final_mlp import OUTPUT as FROZEN, training_data  # noqa: E402
from experiments.g3w.train_mlp_arms import EPOCHS_FILE, FALSE_ALARM, MLP, fodb_false_alarm  # noqa: E402
from src.models.logistic import standardize_inplace  # noqa: E402
from src.models.mlp import build_mlp, fit_mlp, load_ensemble, mlp_scores, save_ensemble  # noqa: E402

NEW_SEEDS = (5, 6, 7, 8, 9)
OUT = E.RESULTS / "ensemble_size"
EXTRA = OUT / "extra_nets.npz"
ZONES = json.loads((E.RESULTS / "zones_g3w2.json").read_text(encoding="utf-8"))
MAX_PAIRS = 200                     # k başına en çok bu kadar ortak ağı olmayan grup çifti
PARTS = ("reddit", "photos", "val")


def train_extra(dev):
    """Tohum 5–9: §8.38'in son modelinin tarifi (aynı veri, ağırlık, standartlaştırma, tur sayısı)."""
    X, y, weight = training_data("B2t")
    mean, std = standardize_inplace(X)
    frozen, epochs = np.load(FROZEN), json.loads(EPOCHS_FILE.read_text(encoding="utf-8"))
    print("sağlama (i): ortalama farkı", np.abs(mean - frozen["mean"]).max(), "std farkı", np.abs(std - frozen["std"]).max(),
          "tur", epochs, "/", int(frozen["epochs"]), flush=True)
    if not (np.allclose(mean, frozen["mean"], atol=1e-4) and np.allclose(std, frozen["std"], rtol=1e-4)):
        raise ValueError("Standartlaştırma değerleri donmuş modelle uyuşmuyor.")
    if epochs != int(frozen["epochs"]) or len(y) != 552_634:
        raise ValueError("Eğitim turu veya satır sayısı değişmiş.")
    nets, weight = [], weight / weight.mean()
    for seed in NEW_SEEDS:
        started = time.time()
        nets.append(fit_mlp(X, y, weight, seed=seed, epochs=epochs, **MLP))
        result = E.evaluate(dev, dev.score(lambda Z: mlp_scores(nets[-1], Z, mean, std)))
        E.print_result(f"tohum {seed} ({time.time() - started:.0f} sn)", result)
    save_ensemble(EXTRA, nets, mean, std, arm="B2t", epochs=epochs, phi=E.PHI, seeds=np.array(NEW_SEEDS))


def load_nets(path, device):
    """npz'deki ağlar tek tek (load_ensemble ortalamasını döndürür; burada her ağın skoru ayrı gerekir)."""
    z, nets = np.load(path), []
    for i in range(int(z["n_nets"])):
        state = {k.removeprefix(f"net{i}_"): torch.from_numpy(z[k]) for k in z.files if k.startswith(f"net{i}_")}
        hidden, dim = state["0.weight"].shape
        net = build_mlp(dim, hidden)
        net.load_state_dict(state)
        nets.append(net.eval().to(device))
    return nets, z["mean"], z["std"]


def decisions(scores):
    """Donmuş sınırlarla karar: 0 gerçek, 1 kararsız, 2 yapay zekâ."""
    return np.where(scores >= ZONES["upper"], 2, np.where(scores <= ZONES["lower"], 0, 1))


def zone_shares(scores):
    d = decisions(scores)
    return [round(100 * (d == k).mean(), 2) for k in (0, 1, 2)]


def measure(dev, net_scores):
    """Her alt küme: geliştirme ölçütleri ve donmuş sınırlarla üç sonuç payları."""
    rows = []
    for k in range(1, 11):
        for members in itertools.combinations(range(10), k):
            s = {p: net_scores[p][list(members)].mean(0) for p in PARTS}
            r = E.evaluate(dev, s)
            reddit, photos = s["reddit"], s["photos"]
            rows.append(dict(
                k=k, members="-".join(map(str, members)), M=100 * r["M"], still=100 * r["still"],
                video=100 * r["video"], openfake_dev=100 * r["photos"], same_size=100 * r["same_size"],
                val_sel=100 * r["val"],
                still_catch=100 * E.catch_rate(reddit, dev.still, dev.real, FALSE_ALARM),
                fodb_false_alarm=100 * fodb_false_alarm(dev, s),
                reddit_real_zones=zone_shares(reddit[dev.real]), reddit_still_zones=zone_shares(reddit[dev.still]),
                fodb_zones=zone_shares(photos[dev.photos_source == "fodb"])))
    return pd.DataFrame(rows)


def stability(net_scores):
    """Ortak ağı olmayan iki k'lık grubun geliştirme görüntülerinde farklı karar verdiği pay."""
    images = np.concatenate([net_scores["reddit"], net_scores["photos"]], axis=1)
    rng, rows = np.random.default_rng(0), []
    for k in range(1, 6):
        pairs = set()
        for _ in range(20 * MAX_PAIRS):
            order = rng.permutation(10)
            pairs.add(frozenset([tuple(sorted(order[:k])), tuple(sorted(order[k:2 * k]))]))
            if len(pairs) == MAX_PAIRS:
                break
        for pair in sorted(pairs, key=sorted):
            a, b = (decisions(images[list(g)].mean(0)) for g in sorted(pair))
            rows.append(dict(k=k, groups=" | ".join("-".join(map(str, g)) for g in sorted(pair)),
                             differ=100 * (a != b).mean(), real_vs_ai=100 * (np.abs(a - b) == 2).mean()))
    return pd.DataFrame(rows)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    dev = E.load_dev()
    if not EXTRA.exists():
        train_extra(dev)
        torch.cuda.empty_cache()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frozen_nets, mean, std = load_nets(FROZEN, device)
    extra_nets, extra_mean, extra_std = load_nets(EXTRA, device)
    if not (np.allclose(mean, extra_mean, atol=1e-4) and np.allclose(std, extra_std, rtol=1e-4)):
        raise ValueError("Ek ağların standartlaştırması donmuş modelle uyuşmuyor.")
    nets = frozen_nets + extra_nets
    net_scores = {p: np.stack([mlp_scores(n, getattr(dev, p), mean, std) for n in nets]) for p in PARTS}
    frozen_scores = dev.score(load_ensemble(FROZEN))
    check = max(np.abs(net_scores[p][:5].mean(0) - frozen_scores[p]).max() for p in PARTS)
    print("sağlama (ii): kayıtlı 5 ağın ortalaması − donmuş model, en büyük fark", check, flush=True)
    if not (check < 1e-4):
        raise ValueError("İlk beş ağın ortalaması donmuş skordan farklı.")

    subsets, stable = measure(dev, net_scores), stability(net_scores)
    destination = E.new_run_dir(OUT) if any(OUT.glob("*.csv")) or (OUT / "summary.json").exists() else OUT
    subsets.to_csv(destination / "subsets.csv", index=False)
    stable.to_csv(destination / "stability.csv", index=False)
    columns = ["M", "val_sel", "still_catch", "fodb_false_alarm"]
    summary = subsets.groupby("k")[columns].agg(["mean", "min", "max"]).round(3)
    flips = stable.groupby("k")[["differ", "real_vs_ai"]].agg(["mean", "max"]).round(3)
    frozen_vs_new = stable[(stable.k == 5) & (stable.groups == "0-1-2-3-4 | 5-6-7-8-9")]
    print(summary.to_string(), "\n", flips.to_string(), "\n", frozen_vs_new.to_string(), flush=True)
    (destination / "summary.json").write_text(json.dumps({
        "metrics_by_k": {str(k): {f"{c}_{s}": float(summary.loc[k, (c, s)]) for c in columns for s in ("mean", "min", "max")}
                         for k in summary.index},
        "decision_change_by_k": {str(k): {f"{c}_{s}": float(flips.loc[k, (c, s)]) for c in ("differ", "real_vs_ai")
                                          for s in ("mean", "max")} for k in flips.index},
        "frozen_vs_new_five": frozen_vs_new[["differ", "real_vs_ai"]].iloc[0].round(3).to_dict(),
        "check_mean_score_difference": float(check),
        "dev_images_for_stability": int(net_scores["reddit"].shape[1] + net_scores["photos"].shape[1]),
    }, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
