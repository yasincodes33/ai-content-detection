#!/usr/bin/env python3
from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ARMS: tuple[tuple[str, float], ...] = (
    ("R0", 0.0725),
    ("R1", 0.15),
    ("R2", 0.25),
    ("R3", 0.35),
)
EPOCHS = 8
OLD_WEIGHT_SUM_REF = 0.9275


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="W3-H Qwen weight sweep runner (no test).")
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    return p.parse_args()


def discover_seeds(cand_dir: Path, cli_seeds: list[int] | None) -> list[int]:
    if cli_seeds:
        return list(cli_seeds)
    found = sorted(
        int(p.stem.split("A2_seed")[-1])
        for p in cand_dir.glob("A2_seed*.npz")
        if p.stem.split("A2_seed")[-1].isdigit()
    )
    return found[:3] if len(found) >= 3 else [0, 1, 2]


def build_weights(old_w: np.ndarray, new_y: np.ndarray, qwen_share: float) -> np.ndarray:
    old_sum = float(old_w.sum())
    if old_sum <= 0.0:
        raise ValueError(f"Invalid old weights sum: {old_sum}")
    old_share = 1.0 - qwen_share
    w_old = old_w.astype(np.float64, copy=True) * (old_share / old_sum)
    w_new = np.empty(len(new_y), dtype=np.float64)
    for cls in (0, 1):
        mask = new_y == cls
        cnt = int(mask.sum())
        if cnt == 0:
            raise ValueError(f"Missing class {cls} in new_y")
        w_new[mask] = (qwen_share / 2.0) / cnt
    w = np.concatenate([w_old, w_new], axis=0)
    if not np.isclose(w.sum(), 1.0, atol=1e-6):
        raise ValueError(f"Weights sum {w.sum()} != 1.0")
    return w


def load_training_data(repo: Path, standardize_inplace: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f_dir = repo / "features" / "g3w3" / "w3f"
    g_dir = repo / "features" / "g3w3" / "w3g"
    m2_csv = repo / "results" / "g3w3" / "w3f" / "w3f_train_M2.csv"

    old_X = np.load(f_dir / "old_pilot_X.npy").astype(np.float32, copy=False)
    old_y = np.load(f_dir / "old_pilot_y.npy").astype(np.int64, copy=False)
    old_w = np.load(f_dir / "old_pilot_weights.npy").astype(np.float64, copy=False)
    if not np.isclose(old_w.sum(), OLD_WEIGHT_SUM_REF, atol=1e-3):
        raise ValueError(f"Expected old weights sum ~{OLD_WEIGHT_SUM_REF}, got {old_w.sum():.6f}")

    arr = np.load(g_dir / "train_A1_A2_A1R.npy")
    if arr.ndim != 4 or arr.shape[1] < 2:
        raise ValueError(f"Unexpected train_A1_A2_A1R.npy shape: {arr.shape}")
    a2 = arr[:, 1, :, :]

    g_rows = pd.read_csv(g_dir / "train_rows.csv")
    m2_rows = pd.read_csv(m2_csv)
    idx_map = {p: i for i, p in enumerate(g_rows["path"].astype(str))}
    order = np.array([idx_map[p] for p in m2_rows["path"].astype(str)], dtype=np.int64)
    a2 = a2[order]

    new_X = a2.reshape(-1, a2.shape[-1]).astype(np.float32, copy=False)
    label_col = next(c for c in ("label", "y", "target") if c in m2_rows.columns)
    new_y = np.repeat(m2_rows[label_col].to_numpy(dtype=np.int64), a2.shape[1])

    X = np.concatenate([old_X, new_X], axis=0).astype(np.float32, copy=True)
    y = np.concatenate([old_y, new_y], axis=0)

    std_res = standardize_inplace(X)
    if isinstance(std_res, tuple) and len(std_res) == 2:
        mean, std = std_res
    else:
        mean = np.zeros(X.shape[1], dtype=np.float32)
        std = np.ones(X.shape[1], dtype=np.float32)
    return X, y, old_w, new_y, np.asarray(mean, dtype=np.float32), np.asarray(std, dtype=np.float32)


def load_eval_sets(repo: Path, E: Any, w3f_train: Any) -> tuple[Any, dict[str, tuple[np.ndarray, pd.DataFrame]]]:
    f_dir = repo / "features" / "g3w3" / "w3f"
    g_dir = repo / "features" / "g3w3" / "w3g"
    res_w3f = repo / "results" / "g3w3" / "w3f"

    dev_params = inspect.signature(E.load_dev).parameters
    dev = E.load_dev() if len(dev_params) == 0 else E.load_dev(repo)

    d2_csv = res_w3f / "w3f_dev_D2_M2.csv"
    if not d2_csv.exists():
        d2_csv = res_w3f / "w3f_dev_D2.csv"

    clean: dict[str, tuple[np.ndarray, pd.DataFrame]] = {
        "D1": w3f_train.read_clean(f_dir / "D1", res_w3f / "w3f_dev_D1.csv"),
        "original": w3f_train.read_clean(f_dir / "D1", res_w3f / "w3f_dev_original.csv"),
        "D2": w3f_train.read_clean(f_dir / "D2_M2", d2_csv),
    }

    stress_X = np.load(g_dir / "stress.npy")
    stress_df = pd.read_csv(g_dir / "stress_rows.csv")
    if stress_X.shape[0] == len(stress_df):
        jpeg50_X, scale384_X = stress_X[:, 0], stress_X[:, 1]
    else:
        jpeg50_X, scale384_X = stress_X[0], stress_X[1]
    clean["jpeg50"] = (jpeg50_X.astype(np.float32, copy=False), stress_df)
    clean["scale384"] = (scale384_X.astype(np.float32, copy=False), stress_df)
    return dev, clean


def make_scorer(ens, mlp_scores):
    return ens


def fit_and_save(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    seed: int,
    mean: np.ndarray,
    std: np.ndarray,
    save_path: Path,
    fit_mlp: Any,
    save_ensemble: Any,
    load_ensemble: Any,
    mlp_cfg: Any,
) -> Any:
    sig = inspect.signature(fit_mlp)
    params = sig.parameters
    cfg = dict(mlp_cfg) if isinstance(mlp_cfg, dict) else {}
    kwargs: dict[str, Any] = {k: v for k, v in cfg.items() if k in params}

    for k in ("sample_weight", "weights", "w"):
        if k in params:
            kwargs[k] = weights / weights.mean()
            break
    for k in ("epochs", "n_epochs"):
        if k in params:
            kwargs[k] = EPOCHS
            break
    if "seed" in params:
        kwargs["seed"] = seed
    if "mean" in params and "std" in params:
        kwargs["mean"] = mean
        kwargs["std"] = std

    model = fit_mlp(X, y, **kwargs)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    save_params = list(inspect.signature(save_ensemble).parameters)
    models = model if isinstance(model, (list, tuple)) else [model]
    if len(save_params) >= 4:
        save_ensemble(save_path, models, mean, std)
    elif len(save_params) == 3:
        save_ensemble(save_path, model, (mean, std))
    else:
        save_ensemble(save_path, model)
    return load_ensemble(save_path, device="cuda")


def check_r0_parity(out, repo, seeds):
    for seed in seeds:
        a = pd.read_csv(out/f"metrics_R0_seed{seed}.csv").query("condition=='D1'").iloc[0]
        b = pd.read_csv(repo/"results/g3w3/w3g"/f"metrics_A2_seed{seed}.csv").query("condition=='D1'").iloc[0]
        for k in ("macro_ai_recall","select_fpr","auc","old_M","old_genimage_auc"):
            assert abs(a[k]-b[k])<1e-6
    return {"checked_seeds":seeds,"all_close":True}


def resolve_g3w2_reference(
    repo: Path,
    out: Path,
    features_dir: Path,
    dev: Any,
    clean: dict[str, tuple[np.ndarray, pd.DataFrame]],
    E: Any,
    w3f_train: Any,
    w3g_train: Any,
    load_ensemble: Any,
    mlp_scores: Any,
) -> dict[str, Any]:
    candidates = [
        getattr(E, "G3W2_ENSEMBLE", None),
        repo / "features" / "g3w2" / "ensemble.npz",
        repo / "features" / "g3w2" / "g3w2_mlp.npz",
        repo / "results" / "g3w" / "params_g3w2.npz",
    ]
    for cand in candidates:
        if cand is None:
            continue
        p = Path(cand)
        if p.exists():
            ens = load_ensemble(p, device="cuda")
            res = w3g_train.evaluate(
                out,
                features_dir,
                "G3W2",
                -1,
                make_scorer(ens, mlp_scores),
                dev,
                clean,
                w3f_train.old_stats,
                w3f_train.metrics_from_scores,
            )
            return {"source": str(p), "evaluated": True, "result": res if isinstance(res, dict) else None}

    for ref_json in (
        repo / "results" / "g3w3" / "w3g" / "G3W2_metrics.json",
        repo / "results" / "g3w3" / "w3f" / "G3W2_metrics.json",
        repo / "results" / "g3w2" / "metrics.json",
    ):
        if ref_json.exists():
            return {"source": str(ref_json), "evaluated": False, "metrics": json.loads(ref_json.read_text(encoding="utf-8"))}
    return {"source": None, "evaluated": False}


def main() -> None:
    args = parse_args()
    repo = args.repo.resolve()
    out = args.out.resolve()
    features_dir = args.features.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cand_out_dir = features_dir / "candidate_models"
    cand_out_dir.mkdir(parents=True, exist_ok=True)

    for p in (repo, repo / "experiments" / "g3w3"):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)

    import experiments.g3w.common as E
    from experiments.g3w.train_mlp_arms import EPOCHS_FILE, MLP
    from src.models.logistic import standardize_inplace
    from src.models.mlp import fit_mlp, load_ensemble, mlp_scores, save_ensemble
    import w3f_train
    import w3g_train

    g_cand_dir = repo / "features" / "g3w3" / "w3g" / "candidate_models"
    seeds = discover_seeds(g_cand_dir, args.seeds)

    X, y, old_w, new_y, mean, std = load_training_data(repo, standardize_inplace)
    dev, clean = load_eval_sets(repo, E, w3f_train)

    arm_summary: dict[str, Any] = {}
    for arm, qwen_share in ARMS:
        weights = build_weights(old_w, new_y, qwen_share)
        arm_summary[arm] = {"qwen_share": qwen_share, "old_share": 1.0 - qwen_share, "seeds": {}}
        for seed in seeds:
            if arm == "R0":
                model_path = g_cand_dir / f"A2_seed{seed}.npz"
                ens = load_ensemble(model_path, device="cuda")
            else:
                model_path = cand_out_dir / f"{arm}_seed{seed}.npz"
                ens = fit_and_save(
                    X,
                    y,
                    weights,
                    seed,
                    mean,
                    std,
                    model_path,
                    fit_mlp,
                    save_ensemble,
                    load_ensemble,
                    MLP,
                )

            eval_res = w3g_train.evaluate(
                out,
                features_dir,
                arm,
                seed,
                make_scorer(ens, mlp_scores),
                dev,
                clean,
                w3f_train.old_stats,
                w3f_train.metrics_from_scores,
            )
            print(arm,seed,eval_res["macro_ai_recall"],eval_res["select_fpr"],flush=True)
            arm_summary[arm]["seeds"][str(seed)] = {
                "model_path": str(model_path),
                "reused": arm == "R0",
                "evaluated": True,
                "has_result": eval_res is not None,
            }

    g3w2_ref = resolve_g3w2_reference(
        repo,
        out,
        features_dir,
        dev,
        clean,
        E,
        w3f_train,
        w3g_train,
        load_ensemble,
        mlp_scores,
    )
    r0_parity = check_r0_parity(out, repo, seeds)
    (out / "r0_parity.json").write_text(json.dumps(r0_parity, indent=2), encoding="utf-8")

    summary = {
        "epochs": EPOCHS,
        "epochs_file": str(EPOCHS_FILE),
        "seeds": seeds,
        "no_test": True,
        "arms": arm_summary,
        "g3w2_reference": g3w2_ref,
        "r0_parity": r0_parity,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
