"""
Comprehensive Experimental Suite for Reduced-Round DES Neural Distinguishers.

Experiments:
1. Multi-Seed Round Sweep (n = 20,000 per round, 5 independent seeds):
   - Rounds: r in {1, 2, 3, 4, 5, 6, 7, 8, 16}
   - Key modes: Random-Key (fresh key per sample) vs. Fixed-Key (1 fixed key per seed)
   - Neural models: FCNN, CNN1D (naive), ResNet1D (2-ch Gohr-style),
     Transformer-Byte (T=16), Transformer-Nibble (T=32)
   - Classical ML baselines: LogisticRegression, LightGBM, XGBoost
   - Metrics: Accuracy, AUC-ROC, F1 (mean +/- std across seeds) + exact pooled binomial p-value.

2. Data Scaling Experiment (n in {4,000, 20,000, 100,000, 500,000}, 3 seeds):
   - Rounds: r in {1, 2, 3}
   - Both Random-Key and Fixed-Key

3. Bit-level Interpretability / Feature Importance & Self-Attention at r=1.

Supports --xgb-only to backfill XGBoost into saved JSON checkpoints if installed separately.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

try:
    import xgboost as xgb
except ImportError:
    xgb = None

from des_engine import des_encrypt_bits
from models import build_model, count_parameters

CODE_DIR = Path(__file__).resolve().parent
OUT_DIR = CODE_DIR / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def generate_dataset(
    rounds: int,
    n_total: int,
    seed: int,
    fixed_key: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate balanced binary dataset X in {0,1}^128, y in {0,1} with stratified 80/20 split.
    Positive (y=1): [bits(m) || bits(DES_r(k, m))].
    Negative (y=0): [bits(m) || bits(u)], u ~ Uniform({0,1}^64).
    """
    rng = np.random.default_rng(seed)
    n_pos = n_total // 2
    n_neg = n_total - n_pos

    pt_pos = rng.integers(0, 2, size=(n_pos, 64), dtype=np.uint8)
    if fixed_key:
        k_pos = rng.integers(0, 2, size=(1, 64), dtype=np.uint8)
    else:
        k_pos = rng.integers(0, 2, size=(n_pos, 64), dtype=np.uint8)
    ct_pos = des_encrypt_bits(pt_pos, k_pos, rounds=rounds)

    pt_neg = rng.integers(0, 2, size=(n_neg, 64), dtype=np.uint8)
    ct_neg = rng.integers(0, 2, size=(n_neg, 64), dtype=np.uint8)

    X = np.vstack([
        np.hstack([pt_pos, ct_pos]),
        np.hstack([pt_neg, ct_neg]),
    ]).astype(np.float32)
    y = np.concatenate([np.ones(n_pos, dtype=np.int64), np.zeros(n_neg, dtype=np.int64)])

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, te_idx = next(splitter.split(X, y))
    return X[tr_idx], y[tr_idx], X[te_idx], y[te_idx]


def train_eval_torch_model(
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    seed: int,
    max_epochs: int = 35,
    patience: int = 4,
    batch_size_override: int | None = None,
    lr: float = 1e-3,
) -> dict:
    set_all_seeds(seed)
    model = build_model(model_name)

    val_splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=seed)
    tr_sub_idx, val_idx = next(val_splitter.split(X_tr, y_tr))

    n_tr = len(tr_sub_idx)
    if batch_size_override is not None:
        batch_size = batch_size_override
    elif n_tr <= 5_000:
        batch_size = 256
    elif n_tr <= 30_000:
        batch_size = 1024
    else:
        batch_size = 4096

    tr_X_t = torch.from_numpy(X_tr[tr_sub_idx])
    tr_y_t = torch.from_numpy(y_tr[tr_sub_idx])
    val_X = torch.from_numpy(X_tr[val_idx])
    val_y = torch.from_numpy(y_tr[val_idx])
    te_X = torch.from_numpy(X_te)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_state = None
    no_improve = 0

    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr - batch_size + 1, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            logits = model(tr_X_t[idx])
            loss = criterion(logits, tr_y_t[idx])
            loss.backward()
            optimizer.step()
        rem_start = (n_tr // batch_size) * batch_size
        if n_tr - rem_start >= 2:
            idx = perm[rem_start:]
            optimizer.zero_grad()
            logits = model(tr_X_t[idx])
            loss = criterion(logits, tr_y_t[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            if len(val_X) > 10_000:
                val_losses = []
                for start in range(0, len(val_X), 8192):
                    vlogits = model(val_X[start : start + 8192])
                    val_losses.append(criterion(vlogits, val_y[start : start + 8192]).item() * len(vlogits))
                val_loss = sum(val_losses) / len(val_X)
            else:
                val_loss = criterion(model(val_X), val_y).item()

        if val_loss < best_val_loss - 1e-3:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break
        if best_val_loss < 5e-3:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        probs_list = []
        for start in range(0, len(te_X), 8192):
            logits = model(te_X[start : start + 8192])
            probs_list.append(torch.softmax(logits, dim=-1)[:, 1].numpy())
        probs = np.concatenate(probs_list)

    preds = (probs >= 0.5).astype(np.int64)
    return {
        "acc": float(accuracy_score(y_te, preds)),
        "auc": float(roc_auc_score(y_te, probs)),
        "f1": float(f1_score(y_te, preds, zero_division=0)),
        "n_correct": int((preds == y_te).sum()),
        "n_test": int(len(y_te)),
    }


def train_eval_classical_model(
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    seed: int,
) -> dict:
    if model_name == "LogisticRegression":
        clf = LogisticRegression(max_iter=300, C=1.0, random_state=seed)
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_te)[:, 1]
    elif model_name == "XGBoost":
        if xgb is None:
            raise RuntimeError("xgboost is not installed")
        clf = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=4,
            random_state=seed,
            eval_metric="logloss",
            verbosity=0,
        )
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_te)[:, 1]
    elif model_name == "LightGBM":
        clf = lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=6,
            num_leaves=31,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=4,
            random_state=seed,
            verbose=-1,
        )
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_te)[:, 1]
    else:
        raise ValueError(f"Unknown classical model: {model_name}")

    preds = (probs >= 0.5).astype(np.int64)
    return {
        "acc": float(accuracy_score(y_te, preds)),
        "auc": float(roc_auc_score(y_te, probs)),
        "f1": float(f1_score(y_te, preds, zero_division=0)),
        "n_correct": int((preds == y_te).sum()),
        "n_test": int(len(y_te)),
    }


def aggregate_seed_runs(runs: list[dict]) -> dict:
    accs = np.array([r["acc"] for r in runs])
    aucs = np.array([r["auc"] for r in runs])
    f1s = np.array([r["f1"] for r in runs])
    total_correct = sum(r["n_correct"] for r in runs)
    total_test = sum(r["n_test"] for r in runs)
    pval = float(binomtest(total_correct, total_test, p=0.5, alternative="two-sided").pvalue)
    return {
        "acc_mean": round(float(accs.mean()), 4),
        "acc_std": round(float(accs.std(ddof=1)) if len(accs) > 1 else 0.0, 4),
        "auc_mean": round(float(aucs.mean()), 4),
        "auc_std": round(float(aucs.std(ddof=1)) if len(aucs) > 1 else 0.0, 4),
        "f1_mean": round(float(f1s.mean()), 4),
        "f1_std": round(float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0, 4),
        "pooled_p_value": pval,
        "significant_001": bool(pval < 0.001 and accs.mean() > 0.5),
        "seeds": runs,
    }


def run_round_sweep(
    rounds_list: list[int],
    seeds: list[int],
    n_total: int = 20_000,
    fixed_key: bool = False,
    checkpoint_path: Path | None = None,
) -> dict:
    neural_models = ["FCNN", "CNN1D", "ResNet1D", "Transformer-Byte", "Transformer-Nibble"]
    classical_models = ["LogisticRegression", "LightGBM"] + (["XGBoost"] if xgb is not None else [])
    all_models = neural_models + classical_models

    if checkpoint_path is not None and checkpoint_path.exists():
        results = json.loads(checkpoint_path.read_text())
        for m in all_models:
            results.setdefault(m, {})
    else:
        results = {m: {} for m in all_models}

    for r in rounds_list:
        if all(str(r) in results.get(m, {}) for m in all_models):
            print(f"[{'Fixed' if fixed_key else 'Random'}Key r={r:2d} n={n_total}] (resumed from checkpoint)", flush=True)
            continue
        t0 = time.time()
        per_model_runs = {m: [] for m in all_models}
        for seed in seeds:
            X_tr, y_tr, X_te, y_te = generate_dataset(r, n_total=n_total, seed=seed, fixed_key=fixed_key)
            for m in neural_models:
                res = train_eval_torch_model(
                    m, X_tr, y_tr, X_te, y_te, seed=seed,
                    max_epochs=30, patience=7, batch_size_override=512
                )
                per_model_runs[m].append(res)
            for m in classical_models:
                res = train_eval_classical_model(m, X_tr, y_tr, X_te, y_te, seed=seed)
                per_model_runs[m].append(res)
        for m in all_models:
            results[m][str(r)] = aggregate_seed_runs(per_model_runs[m])
        if checkpoint_path is not None:
            checkpoint_path.write_text(json.dumps(results, indent=2))
        elapsed = time.time() - t0
        summary_str = " | ".join(
            f"{m}: {results[m][str(r)]['acc_mean']:.4f}" for m in ["FCNN", "CNN1D", "ResNet1D", "Transformer-Nibble", "LightGBM"]
        )
        print(f"[{'Fixed' if fixed_key else 'Random'}Key r={r:2d} n={n_total}] ({elapsed:.1f}s) -> {summary_str}", flush=True)
    return results


def run_data_scaling(
    sizes: list[int],
    rounds_list: list[int],
    seeds: list[int],
    fixed_key: bool = False,
    sweep_cache: dict | None = None,
    checkpoint_path: Path | None = None,
) -> dict:
    models = ["FCNN", "CNN1D", "ResNet1D", "Transformer-Byte", "Transformer-Nibble", "LightGBM"] + (["XGBoost"] if xgb is not None else [])
    neural_set = {"FCNN", "CNN1D", "ResNet1D", "Transformer-Byte", "Transformer-Nibble"}
    if checkpoint_path is not None and checkpoint_path.exists():
        out = json.loads(checkpoint_path.read_text())
        for n in sizes:
            out.setdefault(str(n), {})
            for r in rounds_list:
                out[str(n)].setdefault(str(r), {})
    else:
        out = {str(n): {str(r): {} for r in rounds_list} for n in sizes}

    for n_total in sizes:
        for r in rounds_list:
            if all(m in out.get(str(n_total), {}).get(str(r), {}) for m in models):
                print(f"[Scale {'Fixed' if fixed_key else 'Random'} n={n_total:6d} r={r}] (resumed from checkpoint)", flush=True)
                continue
            # Reuse first len(seeds) from n=20,000 sweep if available
            if n_total == 20_000 and sweep_cache is not None:
                for m in models:
                    if m in sweep_cache and str(r) in sweep_cache[m]:
                        cached_runs = sweep_cache[m][str(r)]["seeds"][: len(seeds)]
                        out[str(n_total)][str(r)][m] = aggregate_seed_runs(cached_runs)
                if checkpoint_path is not None:
                    checkpoint_path.write_text(json.dumps(out, indent=2))
                print(f"[Scale {'Fixed' if fixed_key else 'Random'} n={n_total:6d} r={r}] (reused from sweep)", flush=True)
                continue

            t0 = time.time()
            per_model_runs = {m: [] for m in models}
            for seed in seeds:
                X_tr, y_tr, X_te, y_te = generate_dataset(r, n_total=n_total, seed=seed, fixed_key=fixed_key)
                for m in models:
                    if m in neural_set:
                        if n_total <= 4_000:
                            bs_ov, mep, pat, lr_val = 256, 35, 7, 1e-3
                        elif n_total <= 20_000:
                            bs_ov, mep, pat, lr_val = 512, 30, 7, 1e-3
                        elif n_total <= 100_000:
                            bs_ov, mep, pat, lr_val = 4096, 8, 2, 2e-3
                        else:  # 500k compressed high-throughput regime
                            bs_ov, mep, pat, lr_val = 8192, 5, 2, 3e-3
                        res = train_eval_torch_model(
                            m, X_tr, y_tr, X_te, y_te, seed=seed,
                            max_epochs=mep, patience=pat, batch_size_override=bs_ov, lr=lr_val
                        )
                    else:
                        res = train_eval_classical_model(m, X_tr, y_tr, X_te, y_te, seed=seed)
                    per_model_runs[m].append(res)
            for m in models:
                out[str(n_total)][str(r)][m] = aggregate_seed_runs(per_model_runs[m])
            if checkpoint_path is not None:
                checkpoint_path.write_text(json.dumps(out, indent=2))
            elapsed = time.time() - t0
            summary_str = " | ".join(
                f"{m}: {out[str(n_total)][str(r)][m]['acc_mean']:.4f}"
                for m in ["FCNN", "ResNet1D", "Transformer-Byte", "LightGBM"]
            )
            print(f"[Scale {'Fixed' if fixed_key else 'Random'} n={n_total:6d} r={r}] ({elapsed:.1f}s) -> {summary_str}", flush=True)
    return out


def compute_r1_saliency_and_attention(seed: int = 2025) -> dict:
    """Compute FCNN bit saliency and Transformer-Nibble attention map at r=1."""
    X_tr, y_tr, X_te, _ = generate_dataset(rounds=1, n_total=20_000, seed=seed, fixed_key=False)
    set_all_seeds(seed)
    fcnn = build_model("FCNN")
    opt = torch.optim.Adam(fcnn.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    tr_X_t = torch.from_numpy(X_tr)
    tr_y_t = torch.from_numpy(y_tr)
    n_tr_s = len(tr_X_t)
    for _ in range(30):
        fcnn.train()
        perm = torch.randperm(n_tr_s)
        for start in range(0, n_tr_s - 512 + 1, 512):
            idx = perm[start : start + 512]
            opt.zero_grad()
            loss = crit(fcnn(tr_X_t[idx]), tr_y_t[idx])
            loss.backward()
            opt.step()

    fcnn.eval()
    te_tensor = torch.from_numpy(X_te[:1000]).clone().detach().requires_grad_(True)
    logits = fcnn(te_tensor)
    score = logits[:, 1] - logits[:, 0]
    score.sum().backward()
    saliency = te_tensor.grad.abs().mean(dim=0).numpy()
    pt_saliency = saliency[:64]
    ct_saliency = saliency[64:]

    set_all_seeds(seed)
    tr_nib = build_model("Transformer-Nibble")
    opt_t = torch.optim.Adam(tr_nib.parameters(), lr=1e-3)
    for _ in range(35):
        tr_nib.train()
        perm = torch.randperm(n_tr_s)
        for start in range(0, n_tr_s - 512 + 1, 512):
            idx = perm[start : start + 512]
            opt_t.zero_grad()
            loss = crit(tr_nib(tr_X_t[idx]), tr_y_t[idx])
            loss.backward()
            opt_t.step()
    tr_nib.eval()
    attn_map = tr_nib.get_first_layer_attention(torch.from_numpy(X_te[:500])).mean(dim=0).numpy()

    return {
        "pt_saliency_64": [round(float(v), 5) for v in pt_saliency],
        "ct_saliency_64": [round(float(v), 5) for v in ct_saliency],
        "even_bit_mean_pt": round(float(pt_saliency[0::2].mean()), 5),
        "odd_bit_mean_pt": round(float(pt_saliency[1::2].mean()), 5),
        "even_bit_mean_ct": round(float(ct_saliency[0::2].mean()), 5),
        "odd_bit_mean_ct": round(float(ct_saliency[1::2].mean()), 5),
        "transformer_nibble_attn_32x32": [[round(float(v), 5) for v in row] for row in attn_map],
    }


def backfill_xgboost() -> None:
    """Run XGBoost across all saved sweep & scaling configurations and merge into JSONs."""
    if xgb is None:
        raise RuntimeError("xgboost is not installed yet")
    rounds_sweep = [1, 2, 3, 4, 5, 6, 7, 8, 16]
    seeds_5 = [2025, 2026, 2027, 2028, 2029]
    for fixed, fname in [(False, "round_sweep_random_key.json"), (True, "round_sweep_fixed_key.json")]:
        p = OUT_DIR / fname
        data = json.loads(p.read_text())
        data["XGBoost"] = {}
        for r in rounds_sweep:
            runs = []
            for seed in seeds_5:
                X_tr, y_tr, X_te, y_te = generate_dataset(r, n_total=20_000, seed=seed, fixed_key=fixed)
                runs.append(train_eval_classical_model("XGBoost", X_tr, y_tr, X_te, y_te, seed=seed))
            data["XGBoost"][str(r)] = aggregate_seed_runs(runs)
            print(f"[XGB Sweep fixed={fixed} r={r}] acc={data['XGBoost'][str(r)]['acc_mean']:.4f}", flush=True)
        p.write_text(json.dumps(data, indent=2))

    sizes = [4_000, 20_000, 100_000, 500_000]
    seeds_3 = [2025, 2026, 2027]
    for fixed, fname in [(False, "data_scaling_random_key.json"), (True, "data_scaling_fixed_key.json")]:
        p = OUT_DIR / fname
        data = json.loads(p.read_text())
        for n in sizes:
            for r in [1, 2, 3]:
                runs = []
                for seed in seeds_3:
                    X_tr, y_tr, X_te, y_te = generate_dataset(r, n_total=n, seed=seed, fixed_key=fixed)
                    runs.append(train_eval_classical_model("XGBoost", X_tr, y_tr, X_te, y_te, seed=seed))
                data[str(n)][str(r)]["XGBoost"] = aggregate_seed_runs(runs)
                print(f"[XGB Scale fixed={fixed} n={n} r={r}] acc={data[str(n)][str(r)]['XGBoost']['acc_mean']:.4f}", flush=True)
        p.write_text(json.dumps(data, indent=2))


def run_cnn_resnet_ablation(seeds: list[int]) -> dict:
    """Controlled 2x2 factorial ablation at r=1: (1-Ch [m||c] vs 2-Ch (m,c)) x (GAP vs Flatten)."""
    abl_models = ["CNN1D", "CNN1D-Flatten", "ResNet1D-GAP", "ResNet1D"]
    out = {}
    for n_total, bs in [(4_000, 256), (20_000, 512)]:
        out[str(n_total)] = {}
        runs = {m: [] for m in abl_models}
        for seed in seeds:
            X_tr, y_tr, X_te, y_te = generate_dataset(1, n_total=n_total, seed=seed, fixed_key=False)
            for m in abl_models:
                runs[m].append(
                    train_eval_torch_model(
                        m, X_tr, y_tr, X_te, y_te, seed=seed,
                        max_epochs=30, patience=7, batch_size_override=bs
                    )
                )
        for m in abl_models:
            agg = aggregate_seed_runs(runs[m])
            agg["params"] = count_parameters(build_model(m))
            out[str(n_total)][m] = agg
        summary = " | ".join(f"{m}: {out[str(n_total)][m]['acc_mean']:.4f}" for m in abl_models)
        print(f"[Ablation r=1 n={n_total}] -> {summary}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--xgb-only", action="store_true")
    parser.add_argument("--mode", choices=["all", "random", "fixed", "extras"], default="all")
    args = parser.parse_args()

    torch.set_num_threads(4)
    if args.xgb_only:
        backfill_xgboost()
        return

    model_params = {
        m: count_parameters(build_model(m))
        for m in ["FCNN", "CNN1D", "CNN1D-Flatten", "ResNet1D-GAP", "ResNet1D", "Transformer-Byte", "Transformer-Nibble"]
    }
    print("Model parameter counts:", model_params, flush=True)
    if args.mode in ("all", "random"):
        (OUT_DIR / "model_params.json").write_text(json.dumps(model_params, indent=2))

    rounds_sweep = [1, 2, 3, 4, 5, 6, 7, 8, 16]
    seeds_5 = [2025, 2026, 2027, 2028, 2029]
    sizes = [4_000, 20_000, 100_000, 500_000]
    seeds_3 = [2025, 2026, 2027]

    if args.mode in ("all", "random"):
        print("\n=== Phase 1: Round Sweep (Random-Key, n=20,000, 5 seeds) ===", flush=True)
        res_rand = run_round_sweep(rounds_sweep, seeds_5, n_total=20_000, fixed_key=False, checkpoint_path=OUT_DIR / "round_sweep_random_key.json")
        print("\n=== Phase 3: Data Scaling (Random-Key, r in {1,2,3}) ===", flush=True)
        run_data_scaling(sizes, [1, 2, 3], seeds_3, fixed_key=False, sweep_cache=res_rand, checkpoint_path=OUT_DIR / "data_scaling_random_key.json")

    if args.mode in ("all", "fixed"):
        print("\n=== Phase 2: Round Sweep (Fixed-Key, n=20,000, 5 seeds) ===", flush=True)
        res_fixed = run_round_sweep(rounds_sweep, seeds_5, n_total=20_000, fixed_key=True, checkpoint_path=OUT_DIR / "round_sweep_fixed_key.json")
        print("\n=== Phase 4: Data Scaling (Fixed-Key, r in {1,2,3}) ===", flush=True)
        run_data_scaling(sizes, [1, 2, 3], seeds_3, fixed_key=True, sweep_cache=res_fixed, checkpoint_path=OUT_DIR / "data_scaling_fixed_key.json")

    if args.mode in ("all", "extras"):
        print("\n=== Phase 5a: Saliency & Attention Analysis at r=1 ===", flush=True)
        sal = compute_r1_saliency_and_attention(seed=2025)
        (OUT_DIR / "r1_saliency.json").write_text(json.dumps(sal, indent=2))
        print("\n=== Phase 5b: Controlled 2x2 CNN/ResNet Ablation at r=1 ===", flush=True)
        abl = run_cnn_resnet_ablation(seeds_5)
        (OUT_DIR / "ablation_cnn_resnet.json").write_text(json.dumps(abl, indent=2))
    print("Done! Mode=", args.mode, "saved to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
