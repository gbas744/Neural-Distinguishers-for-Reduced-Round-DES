"""Quick 1-seed r=1,2 sanity and timing check before launching full multi-seed sweep."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from run_experiments import generate_dataset, train_eval_torch_model, train_eval_classical_model, xgb

torch.set_num_threads(4)
models_nn = ["FCNN", "CNN1D", "ResNet1D", "Transformer-Byte", "Transformer-Nibble"]
models_cl = ["LogisticRegression", "LightGBM"] + (["XGBoost"] if xgb is not None else [])

for fixed in [False, True]:
    for r in [1, 2]:
        X_tr, y_tr, X_te, y_te = generate_dataset(r, n_total=20_000, seed=2025, fixed_key=fixed)
        print(f"\n=== fixed_key={fixed}, r={r}, n=20k ===")
        for m in models_nn:
            t0 = time.time()
            res = train_eval_torch_model(m, X_tr, y_tr, X_te, y_te, seed=2025, max_epochs=35, patience=6)
            print(f"  {m:20s}: acc={res['acc']:.4f}, auc={res['auc']:.4f}, time={time.time()-t0:.2f}s", flush=True)
        for m in models_cl:
            t0 = time.time()
            res = train_eval_classical_model(m, X_tr, y_tr, X_te, y_te, seed=2025)
            print(f"  {m:20s}: acc={res['acc']:.4f}, auc={res['auc']:.4f}, time={time.time()-t0:.2f}s", flush=True)
