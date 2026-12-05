"""
Generate all publication-grade experimental figures directly from the saved JSON
results in code/results/, guaranteeing 100% consistency between tables and plots.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
MANUSCRIPT_DIR = ROOT_DIR / "springer_manuscript"
RES_DIR = CODE_DIR / "results"
FIG_DIR = (MANUSCRIPT_DIR / "figures") if MANUSCRIPT_DIR.exists() else (ROOT_DIR / "figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 300,
})


def load_json(name: str) -> dict:
    return json.loads((RES_DIR / name).read_text())


def plot_round_curves(res_rand: dict, res_fixed: dict) -> None:
    rounds = [1, 2, 3, 4, 5, 6, 7, 8, 16]
    r_strs = [str(r) for r in rounds]
    x_pos = np.arange(len(rounds))

    models = [
        ("FCNN", "#1f77b4", "o", "-"),
        ("ResNet1D", "#2ca02c", "s", "-"),
        ("Transformer-Nibble", "#ff7f0e", "^", "-"),
        ("Transformer-Byte", "#9467bd", "D", "--"),
        ("CNN1D", "#d62728", "v", "-."),
        ("XGBoost", "#8c564b", "P", ":"),
        ("LightGBM", "#17becf", "*", ":"),
        ("LogisticRegression", "#7f7f7f", "x", ":"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=300, sharey=False)
    for ax, metric, ylabel, title in [
        (axes[0], "acc", "Classification Accuracy", "(a) Accuracy vs. Feistel Rounds (Random-Key, n=20k)"),
        (axes[1], "auc", "AUC-ROC", "(b) AUC-ROC vs. Feistel Rounds (Random-Key, n=20k)"),
    ]:
        # 95% chance band for n_test=4000 (pooled 20,000 -> tighter, show single-seed CI +/-0.0155)
        ax.axhspan(0.4845, 0.5155, color="#cbd5e1", alpha=0.45, label="95% Chance Band (n_test=4k)")
        ax.axhline(0.50, color="#475569", linestyle="--", linewidth=1.1, label="Random Chance (0.50)")

        for m, col, mk, ls in models:
            means = [res_rand[m][r][f"{metric}_mean"] for r in r_strs]
            stds = [res_rand[m][r][f"{metric}_std"] for r in r_strs]
            ax.errorbar(
                x_pos, means, yerr=stds, label=m, color=col,
                marker=mk, linestyle=ls, linewidth=1.7, markersize=5.2, capsize=2.5
            )

        ax.set_xticks(x_pos)
        ax.set_xticklabels(r_strs)
        ax.set_xlabel("Number of DES Feistel Rounds (r)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.44, 1.04)
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06), frameon=True)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(FIG_DIR / "fig4_round_curves.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_round_curves.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_grouped_bars(res_rand: dict, res_fixed: dict) -> None:
    models = [
        "FCNN", "ResNet1D", "Transformer-Nibble", "Transformer-Byte",
        "CNN1D", "XGBoost", "LightGBM", "LogisticRegression"
    ]
    short_names = [
        "FCNN", "ResNet1D\n(2-Ch)", "Trans.\nNibble", "Trans.\nByte",
        "CNN1D\n(Naive)", "XGBoost", "LightGBM", "LogReg"
    ]
    rounds_focus = ["1", "2", "3"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4), dpi=300, sharey=True)
    x = np.arange(len(models))
    w = 0.25

    for ax, res, title in [
        (axes[0], res_rand, "(a) Random-Key Setting (n = 20,000, 5 seeds)"),
        (axes[1], res_fixed, "(b) Fixed-Key Setting (n = 20,000, 5 seeds)"),
    ]:
        ax.axhline(0.50, color="#475569", linestyle="--", linewidth=1.1, zorder=1)
        for idx, (r, col) in enumerate(zip(rounds_focus, colors)):
            means = [res[m][r]["acc_mean"] for m in models]
            stds = [res[m][r]["acc_std"] for m in models]
            bars = ax.bar(
                x + (idx - 1) * w, means, width=w, yerr=stds, capsize=2.5,
                label=f"r = {r}", color=col, alpha=0.88, edgecolor="#1e293b", linewidth=0.5, zorder=3
            )
            if r == "1":
                for b, val, sd in zip(bars, means, stds):
                    ax.text(
                        b.get_x() + b.get_width() / 2, val + sd + 0.018,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90, fontweight="bold"
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(short_names, fontsize=8.0)
        ax.set_ylim(0.42, 1.16)
        ax.set_title(title)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Classification Accuracy (Mean +/- SD)")
    axes[1].legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_grouped_bars.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig5_grouped_bars.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_auc_heatmaps(res_rand: dict, res_fixed: dict) -> None:
    models = [
        "FCNN", "ResNet1D", "Transformer-Nibble", "Transformer-Byte",
        "CNN1D", "XGBoost", "LightGBM", "LogisticRegression"
    ]
    rounds = ["1", "2", "3", "4", "5", "6", "7", "8", "16"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.4), dpi=300, sharey=True)
    for idx, (ax, res, title) in enumerate([
        (axes[0], res_rand, "(a) Random-Key Mean AUC-ROC"),
        (axes[1], res_fixed, "(b) Fixed-Key Mean AUC-ROC"),
    ]):
        mat = np.array([[res[m][r]["auc_mean"] for r in rounds] for m in models])
        sns.heatmap(
            mat, ax=ax, annot=True, fmt=".4f", cmap="RdYlGn",
            vmin=0.45, vmax=1.00, cbar=(idx == 1),
            cbar_kws={"label": "Mean AUC-ROC"} if idx == 1 else None,
            xticklabels=[f"R{r}" for r in rounds],
            yticklabels=models if idx == 0 else False,
            linewidths=0.5, annot_kws={"size": 7.5}
        )
        ax.set_title(title)
        ax.set_xlabel("DES Feistel Rounds")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_auc_heatmap.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig6_auc_heatmap.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_data_scaling(scale_rand: dict, scale_fixed: dict) -> None:
    sizes = ["4000", "20000", "100000", "500000"]
    size_labels = ["4k", "20k", "100k", "500k"]
    x = np.arange(len(sizes))
    models = [
        ("FCNN", "#1f77b4", "o", "-"),
        ("ResNet1D", "#2ca02c", "s", "-"),
        ("Transformer-Nibble", "#ff7f0e", "^", "-"),
        ("Transformer-Byte", "#9467bd", "D", "--"),
        ("CNN1D", "#d62728", "v", "-."),
        ("XGBoost", "#8c564b", "P", ":"),
        ("LightGBM", "#17becf", "*", ":"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.8), dpi=300, sharex=True, sharey=True)
    for row_idx, (data, mode_label) in enumerate([(scale_rand, "Random-Key"), (scale_fixed, "Fixed-Key")]):
        for col_idx, r in enumerate(["1", "2", "3"]):
            ax = axes[row_idx, col_idx]
            ax.axhline(0.50, color="#475569", linestyle="--", linewidth=1.0)
            for m, col, mk, ls in models:
                means = [data[s][r][m]["acc_mean"] for s in sizes]
                stds = [data[s][r][m]["acc_std"] for s in sizes]
                ax.errorbar(
                    x, means, yerr=stds, label=m, color=col, marker=mk,
                    linestyle=ls, linewidth=1.6, markersize=4.8, capsize=2.2
                )
            ax.set_title(f"{mode_label} (r = {r})")
            ax.grid(True, linestyle=":", alpha=0.5)
            ax.set_ylim(0.45, 1.04)
            if row_idx == 1:
                ax.set_xticks(x)
                ax.set_xticklabels(size_labels)
                ax.set_xlabel("Dataset Size (n samples)")
            if col_idx == 0:
                ax.set_ylabel("Accuracy")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.05), frameon=True)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(FIG_DIR / "fig7_data_scaling.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig7_data_scaling.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_classical_and_saliency(classical: dict, sal: dict) -> None:
    rounds = [1, 2, 3, 4, 5, 6, 7, 8, 16]
    r_strs = [str(r) for r in rounds]
    x = np.arange(len(rounds))

    sac_dev = [classical["sac_bic"][r]["sac_mean_abs_dev"] for r in r_strs]
    bic_corr = [classical["sac_bic"][r]["bic_max_abs_corr"] for r in r_strs]
    hamming = [classical["sac_bic"][r]["mean_hamming_diff"] / 64.0 for r in r_strs]
    bit_bias = [classical["bitwise_corr_random_key"][r]["max_bit_bias"] for r in r_strs]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.3), dpi=300)

    # Panel A: Classical diffusion & correlation metrics
    ax = axes[0]
    ax.plot(x, sac_dev, "o-", color="#1f77b4", lw=1.8, label="SAC Mean |P(flip) - 0.5|")
    ax.plot(x, bic_corr, "s--", color="#ff7f0e", lw=1.8, label="BIC Max |Corr|")
    ax.plot(x, bit_bias, "^-.", color="#d62728", lw=1.8, label="Max KPA |P(m_i=c_j) - 0.5|")
    ax.plot(x, hamming, "D:", color="#2ca02c", lw=1.8, label="Avalanche Ratio (dH / 64)")
    ax.axhline(0.50, color="#64748b", linestyle=":", lw=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(r_strs)
    ax.set_xlabel("DES Feistel Rounds (r)")
    ax.set_ylabel("Metric Value")
    ax.set_title("(a) Classical Diffusion (SAC/BIC) vs. KPA Bias")
    ax.legend(loc="upper right", fontsize=7.4, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel B: FCNN input gradient saliency at r=1 across bit indices 0..63
    ax = axes[1]
    bits = np.arange(64)
    pt_sal = np.array(sal["pt_saliency_64"])
    ct_sal = np.array(sal["ct_saliency_64"])
    ax.plot(bits, pt_sal, "o-", markersize=3.0, lw=1.1, color="#1f77b4", alpha=0.85, label="Plaintext m[0..63]")
    ax.plot(bits, ct_sal, "s--", markersize=3.0, lw=1.1, color="#d62728", alpha=0.85, label="Ciphertext c[0..63]")
    ax.set_xlabel("Bit Index j in 64-bit Block")
    ax.set_ylabel("Mean |d(logit_1 - logit_0) / dx_j|")
    ax.set_title("(b) FCNN Saliency at r = 1 (Even-Bit Spikes)")
    ax.set_ylim(0.35, 1.52)
    ax.legend(loc="upper right", ncol=2, fontsize=7.4, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel C: Transformer-Nibble 32x32 self-attention map at r=1
    ax = axes[2]
    attn = np.array(sal["transformer_nibble_attn_32x32"])
    im = ax.imshow(attn, cmap="viridis", aspect="auto")
    ax.axhline(15.5, color="white", linestyle="--", lw=0.8)
    ax.axvline(15.5, color="white", linestyle="--", lw=0.8)
    ax.set_xlabel("Key Token Index (0-15: m, 16-31: c)")
    ax.set_ylabel("Query Token Index (0-15: m, 16-31: c)")
    ax.set_title("(c) Transformer-Nibble Attention (r = 1)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Attention Weight")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_classical_saliency.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig8_classical_saliency.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    res_rand = load_json("round_sweep_random_key.json")
    res_fixed = load_json("round_sweep_fixed_key.json")
    scale_rand = load_json("data_scaling_random_key.json")
    scale_fixed = load_json("data_scaling_fixed_key.json")
    classical = load_json("classical_baselines.json")
    sal = load_json("r1_saliency.json")

    plot_round_curves(res_rand, res_fixed)
    plot_grouped_bars(res_rand, res_fixed)
    plot_auc_heatmaps(res_rand, res_fixed)
    plot_data_scaling(scale_rand, scale_fixed)
    plot_classical_and_saliency(classical, sal)
    print("All experimental figures generated in", FIG_DIR)
