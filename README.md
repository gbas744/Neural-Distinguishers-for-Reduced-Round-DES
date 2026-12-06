# Neural Distinguishers for Reduced-Round DES

Official code, verified FIPS 46-3 reduced-round DES engine, classical cryptographic baselines, precomputed JSON experiment checkpoints, and figure/table reproduction suite for:

> **Neural Distinguishers for Reduced-Round DES: A Systematic Round-Threshold, Architectural, and Key-Regime Analysis**  
> Hussein Aly Jad, Yasmin Abdelfattah, Habiba Yasser, Reem Mohsen, and Mona Kashkoush

---

## Overview

This repository provides a statistically rigorous multi-seed benchmark for single-block known-plaintext distinguishers on reduced-round DES ($r \in \{1, 2, 3, 4, 5, 6, 7, 8, 16\}$) under both **Random-Key** (fresh 56-bit effective key per block) and **Fixed-Key** (constant key across samples per seed) threat models, alongside dataset scaling up to $n = 500{,}000$ blocks and classical cryptographic tests.

### Key Findings

1. **Exact Round-1 Bit-Identity Proof ($c_{2j} = m_{2j}$):** Under FIPS 46-3 DES with unconditional $\mathrm{IP}$, final 32-bit swap, and $\mathrm{IP}^{-1}$, round 1 leaves all 32 even ciphertext bit indices identically equal to the corresponding plaintext bits regardless of the key, explaining both linear-model collapse (`LogisticRegression`: `0.5044`, $p=0.2159$) and naive single-channel 1D-CNN failure (`CNN1D`: `0.5044`).
2. **Bit-Aligned 2-Channel ResNet Resolution:** Stacking $(m, c)$ as a $(2 \times 64)$ tensor (`ResNet1D`) aligns $(m_j, c_j)$ at spatial offset $0$ and eliminates pooling collapse, reaching `0.9999 ± 0.0001` at $r=1$ (`n=20,000`) and `1.0000 ± 0.0000` at `n=4,000` with the 3,378-parameter `ResNet1D-GAP` variant.
3. **Byte ($T=16$) vs. Nibble ($T=32$) Transformers:** Byte-level tokens outperform S-box-aligned 4-bit nibble tokens at $r=1$ (`0.9751 ± 0.0140` vs. `0.7106 ± 0.1197` Random-Key; `0.9752` vs. `0.7818` Fixed-Key).
4. **Random-Key vs. Fixed-Key Round Thresholds ($R^*$):**
   - **Random-Key ($R^*_{\text{Random}} = 2$):** Every tested model collapses to chance (`[0.4931, 0.5045]`, pooled binomial $p \ge 0.0518$) for all $r \ge 2$, remaining invariant up to `n = 500,000`.
   - **Fixed-Key ($R^*_{\text{Fixed}} = 3$):** At $r=2$, gradient-boosted trees exploit fixed round-1 S-box dependencies already at `n=20,000` (`XGBoost`: `0.5367`, $p = 3.13 \times 10^{-25}$; `LightGBM`: `0.5298`, $p = 3.22 \times 10^{-17}$) and scale at `n = 500,000` to `0.7921` (`AUC = 0.8748`) and `0.7408` (`AUC = 0.8154`), while 2-channel `ResNet1D` exhibits a sharp neural phase transition to `0.6701` (`AUC = 0.7368`, $p < 10^{-100}$) before total collapse at $r \ge 3$ (`[0.4994, 0.5015]`, $p \ge 0.0927$ at `500k`).

<p align="center">
  <img src="figures/fig4_round_curves.png" alt="Round Sweep Curves" width="48%"/>
  <img src="figures/fig7_data_scaling.png" alt="Data Scaling Curves" width="48%"/>
</p>

---

## Repository Structure

```text
.
├── code/
│   ├── des_engine.py              # Vectorized FIPS 46-3 DES engine (1..16 rounds) + test-vector check
│   ├── models.py                  # FCNN, CNN1D (Naive & Flatten), ResNet1D (2-Ch & GAP), Transformers
│   ├── run_experiments.py         # Multi-seed round sweeps, Random/Fixed-Key scaling, ablation, saliency
│   ├── classical_tests.py         # SAC, BIC, KPA bitwise correlation, and NIST SP 800-22 core tests
│   ├── smoke_test_r1.py           # Fast 1-seed sanity check on r in {1, 2}
│   ├── generate_diagrams.py       # Architectural & Feistel pipeline diagrams (fig1 - fig3)
│   ├── plot_figures.py            # Experimental charts from JSON checkpoints (fig4 - fig8)
│   ├── generate_latex_tables.py   # Converts JSON checkpoints to LaTeX tables
│   └── results/                   # Precomputed multi-seed JSON logs & generated_tables.tex
├── figures/                       # Pre-rendered PNG figures (fig1 - fig8)
├── requirements.txt
└── README.md
```

---

## Installation

Python **3.10+** (developed and evaluated on **Python 3.12**) is required.

```bash
git clone https://github.com/gbas744/Neural-Distinguishers-for-Reduced-Round-DES.git
cd Neural-Distinguishers-for-Reduced-Round-DES

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

---

## Usage & Reproducibility Guide

### 1. Verify the FIPS 46-3 DES Implementation
Validates 10,000 random `(plaintext, key)` pairs against `cryptography`'s `TripleDES(k, k, k)` reference plus the manuscript test vector (`pt=07e019feef63cb61`, `key=db978d7266c994fe` $\to$ `ct=5997ff4b5be59e54`):

```bash
python code/des_engine.py
```

### 2. Quick Single-Seed Sanity Check (`r = 1, 2`)
Runs a fast 1-seed check (`seed = 2025`, `n = 20,000`) across all neural and classical models for `r in {1, 2}` under both Random-Key and Fixed-Key sampling:

```bash
python code/smoke_test_r1.py
```

### 3. Regenerate Manuscript Figures & LaTeX Tables from Saved Checkpoints
Precomputed experimental results for all multi-seed sweeps (`code/results/*.json`) are included so you can reproduce every figure and table in seconds without retraining:

```bash
python code/generate_diagrams.py
python code/plot_figures.py
python code/generate_latex_tables.py
```

Generated figures are saved to `figures/` (`.png` at 300 DPI and vector `.pdf`), and LaTeX tables are written to `code/results/generated_tables.tex`.

### 4. Re-Run Classical Cryptographic Baselines
Runs Strict Avalanche Criterion (SAC), Bit Independence Criterion (BIC), Known-Plaintext Attack (KPA) bitwise correlation, and core NIST SP 800-22 statistical tests (`Monobit Frequency`, `Block Frequency M=128`, `Runs`, `Forward Cumulative Sums`) across $r \in \{1, 2, 3, 4, 5, 6, 7, 8, 16\}$ and saves `code/results/classical_baselines.json`:

```bash
python code/classical_tests.py
```

### 5. Re-Run Full Neural & GBDT Experiments from Scratch
> **Note on Checkpoints:** `code/run_experiments.py` automatically resumes from existing JSON files in `code/results/`. To re-run experiments cleanly from scratch, move or delete `code/results/*.json` first.

```bash
# Run everything (Random-Key + Fixed-Key sweeps, scaling, saliency, and 2x2 ablation)
python code/run_experiments.py --mode all

# Or run individual experiment phases independently:
python code/run_experiments.py --mode random   # Phase 1 & 3: Random-Key sweep (5 seeds) + scaling (3 seeds)
python code/run_experiments.py --mode fixed    # Phase 2 & 4: Fixed-Key sweep (5 seeds) + scaling (3 seeds)
python code/run_experiments.py --mode extras   # Phase 5: r=1 FCNN saliency/Transformer attn + 2x2 ablation
```

If `xgboost` is installed separately later, you can backfill only XGBoost runs into existing JSON checkpoints:

```bash
python code/run_experiments.py --xgb-only
```

---

## Evaluated Models

| Model Key | Architecture / Family | Params | Input Representation |
| :--- | :--- | :---: | :--- |
| `FCNN` | 2-hidden-layer MLP (`128 -> 256 -> 128 -> 2`) | 66,178 | Concatenated bits `(B, 128)` |
| `CNN1D` | Naive 1-Ch CNN (`Conv1D + MaxPool + GAP`) | 8,546 | Concatenated `[m \|\| c]` `(B, 1, 128)` |
| `CNN1D-Flatten` | 1-Ch CNN Ablation (`MaxPool + Flatten(1856)`) | 246,370 | Concatenated `[m \|\| c]` `(B, 1, 128)` |
| `ResNet1D` | 2-Ch Gohr-style 1D-ResNet (`Flatten(1024)`) | 69,202 | Bit-aligned `(m, c)` `(B, 2, 64)` |
| `ResNet1D-GAP` | 2-Ch Gohr-style 1D-ResNet (`GAP(16)`) | 3,378 | Bit-aligned `(m, c)` `(B, 2, 64)` |
| `Transformer-Byte` | 1-layer Transformer Encoder (`4 heads, d=32`) | 9,410 | 8-bit byte tokens `(B, 16, 8)` |
| `Transformer-Nibble` | 1-layer Transformer Encoder (`4 heads, d=32`) | 9,794 | 4-bit nibble tokens `(B, 32, 4)` |
| `LogisticRegression` | L2-regularized linear classifier (`C=1.0`) | — | Concatenated bits `(B, 128)` |
| `XGBoost` | Histogram GBDT (`200 trees, depth=6, lr=0.1`) | — | Concatenated bits `(B, 128)` |
| `LightGBM` | Leaf-wise GBDT (`200 trees, leaves=31, depth=6`) | — | Concatenated bits `(B, 128)` |

### Deterministic Experimental Seeds
- **Multi-seed Round Sweep (`n = 20,000`, `r in {1, 2, 3, 4, 5, 6, 7, 8, 16}`):** `seeds = [2025, 2026, 2027, 2028, 2029]` (80/20 stratified train/test split; `N_pool = 20,000` test blocks per `(round, model)`).
- **Dataset Scaling (`n in {4k, 20k, 100k, 500k}`, `r in {1, 2, 3}`):** `seeds = [2025, 2026, 2027]`.

---

## Citation

If you use this codebase or experimental benchmarks in your research, please cite:

```bibtex
@article{jad2026des_neural,
  title   = {Neural Distinguishers for Reduced-Round DES: A Systematic Round-Threshold, Architectural, and Key-Regime Analysis},
  author  = {Hussein Aly Jad and Abdelrahman Mohamed Youssef , Yasmin Abdelfattah, Habiba Yasser, Reem Mohsen, Mona Kashkoush},
  journal = {Manuscript submitted for publication},
  year    = {2026},
  url     = {https://github.com/gbas744/Neural-Distinguishers-for-Reduced-Round-DES}
}
```
