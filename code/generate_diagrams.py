"""
Generate clean, publication-grade architectural & cryptographic diagrams
for the Springer manuscript (replacing clipart and cropped textbook figures).
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch

ROOT_DIR = Path(__file__).resolve().parent.parent
MANUSCRIPT_DIR = ROOT_DIR / "springer_manuscript"
OUT_DIR = (MANUSCRIPT_DIR / "figures") if MANUSCRIPT_DIR.exists() else (ROOT_DIR / "figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _box(
    ax, x, y, w, h, text,
    fc="#EEF4FA", ec="#1D4E89", lw=1.4, fontsize=9.5,
    fontweight="bold", text_color="#112A46", subtext=None, subsize=None
):
    rect = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(rect)
    if subtext:
        ss = subsize if subsize is not None else max(6.8, fontsize - 1.6)
        ax.text(x + w / 2, y + h * 0.65, text, ha="center", va="center",
                fontsize=fontsize, fontweight=fontweight, color=text_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.27, subtext, ha="center", va="center",
                fontsize=ss, color="#334E68", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, fontweight=fontweight, color=text_color, zorder=4)


def _arrow(ax, x1, y1, x2, y2, color="#1D4E89", lw=1.35):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.22,head_length=0.34",
            color=color, lw=lw,
        ),
        zorder=2
    )


def draw_des_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(12.2, 3.2), dpi=300)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    y_main = 1.75
    _box(ax, 0.15, y_main, 1.35, 0.90, r"Plaintext $m$", subtext="64 bits", fc="#E6F4EA", ec="#1E6B3A", text_color="#134625")
    _arrow(ax, 1.52, y_main + 0.45, 1.88, y_main + 0.45)

    _box(ax, 1.90, y_main, 1.40, 0.90, "Initial Perm.", subtext=r"$\mathrm{IP}\;(64 \to 64)$", fc="#EEF4FA", ec="#1D4E89")
    _arrow(ax, 3.32, y_main + 0.45, 3.68, y_main + 0.45)

    _box(ax, 3.70, y_main, 1.35, 0.90, "Split Halves", subtext=r"$L_0\,(32) \parallel R_0\,(32)$", fc="#EEF4FA", ec="#1D4E89")
    _arrow(ax, 5.07, y_main + 0.45, 5.43, y_main + 0.45)

    _box(ax, 5.45, y_main - 0.05, 1.75, 1.00, r"$r$ Feistel Rounds", subtext=r"Configurable $1 \leq r \leq 16$", fc="#FFF4E6", ec="#C85A17", text_color="#7A2E05")
    _arrow(ax, 7.22, y_main + 0.45, 7.58, y_main + 0.45)

    _box(ax, 7.60, y_main, 1.28, 0.90, "32-bit Swap", subtext=r"$(R_r \parallel L_r)$", fc="#EEF4FA", ec="#1D4E89")
    _arrow(ax, 8.90, y_main + 0.45, 9.26, y_main + 0.45)

    _box(ax, 9.28, y_main, 1.30, 0.90, r"Inverse $\mathrm{IP}$", subtext=r"$\mathrm{IP}^{-1}\;(64 \to 64)$", fc="#EEF4FA", ec="#1D4E89")
    _arrow(ax, 10.60, y_main + 0.45, 10.96, y_main + 0.45)

    _box(ax, 10.98, y_main, 1.10, 0.90, r"Ciphertext $c$", subtext="64 bits", fc="#FDECEC", ec="#A61B1B", text_color="#6E0E0E")

    # Key Schedule row below
    y_key = 0.35
    _box(ax, 0.15, y_key, 1.35, 0.80, r"Master Key $k$", subtext="64-bit (56 eff.)", fc="#F4EFFA", ec="#5B3A99", text_color="#381E6B")
    _arrow(ax, 1.52, y_key + 0.40, 2.38, y_key + 0.40, color="#5B3A99")
    _box(ax, 2.40, y_key, 1.65, 0.80, "PC-1 & Shifts", subtext=r"$C_i, D_i\;(28+28)$", fc="#F4EFFA", ec="#5B3A99", text_color="#381E6B")
    _arrow(ax, 4.07, y_key + 0.40, 4.93, y_key + 0.40, color="#5B3A99")
    _box(ax, 4.95, y_key, 2.75, 0.80, "PC-2 Subkey Selection", subtext=r"$K_1, \dots, K_r$ (48 bits each)", fc="#F4EFFA", ec="#5B3A99", text_color="#381E6B")

    _arrow(ax, 6.32, y_key + 0.82, 6.32, y_main - 0.08, color="#5B3A99", lw=1.4)
    ax.text(6.48, 1.38, r"$K_i$ (48 bits)", fontsize=9, color="#5B3A99", fontweight="bold")

    ax.set_title(r"Reduced-Round DES Encryption Pipeline (Unconditional $\mathrm{IP}$, Final Swap, and $\mathrm{IP}^{-1}$)",
                 fontsize=11, fontweight="bold", color="#112A46", pad=4)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_des_pipeline.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig1_des_pipeline.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def draw_feistel_round() -> None:
    fig, ax = plt.subplots(figsize=(11.0, 5.2), dpi=300)
    ax.set_xlim(0, 11.0)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # Left Panel: Single Feistel Round i
    ax.text(2.4, 4.9, r"One Feistel Round ($i = 1, \dots, r$)", ha="center", va="center",
            fontsize=11, fontweight="bold", color="#112A46")

    rnd_box = FancyBboxPatch((0.35, 1.02), 4.10, 2.86, boxstyle="round,pad=0.05,rounding_size=0.1",
                             facecolor="#F8FAFC", edgecolor="#64748B", linestyle="--", linewidth=1.2, zorder=1)
    ax.add_patch(rnd_box)

    _box(ax, 0.62, 4.10, 1.60, 0.56, r"$L_{i-1}$ (32 bits)", fc="#E6F4EA", ec="#1E6B3A")
    _box(ax, 2.58, 4.10, 1.60, 0.56, r"$R_{i-1}$ (32 bits)", fc="#EEF4FA", ec="#1D4E89")

    _box(ax, 0.62, 0.24, 1.60, 0.56, r"$L_i = R_{i-1}$", fc="#EEF4FA", ec="#1D4E89")
    _box(ax, 2.58, 0.24, 1.60, 0.56, r"$R_i = L_{i-1} \oplus F$", fc="#FFF4E6", ec="#C85A17", text_color="#7A2E05")

    _box(ax, 2.00, 2.55, 1.38, 0.72, r"$F(R_{i-1}, K_i)$", subtext="32-bit output", fc="#FFF4E6", ec="#C85A17", text_color="#7A2E05")

    xor_x, xor_y = 1.42, 2.05
    circ = patches.Circle((xor_x, xor_y), 0.20, facecolor="#FFFFFF", edgecolor="#C85A17", linewidth=1.6, zorder=4)
    ax.add_patch(circ)
    ax.text(xor_x, xor_y, r"$\oplus$", ha="center", va="center", fontsize=12, fontweight="bold", color="#C85A17", zorder=5)

    _arrow(ax, 1.42, 4.08, 1.42, 2.27, color="#1E6B3A")
    ax.plot([3.38, 3.38], [4.08, 3.60], color="#1D4E89", lw=1.4, zorder=2)
    ax.plot([3.38, 2.69], [3.60, 3.60], color="#1D4E89", lw=1.4, zorder=2)
    _arrow(ax, 2.69, 3.60, 2.69, 3.30, color="#1D4E89")
    ax.plot([3.38, 3.38], [3.60, 1.60], color="#1D4E89", lw=1.4, zorder=2)

    # K_i placed cleanly outside the dashed box
    _arrow(ax, 4.65, 2.91, 3.41, 2.91, color="#5B3A99")
    ax.text(4.72, 2.91, r"$K_i$ (48b)", ha="left", va="center", fontsize=8.8, fontweight="bold", color="#5B3A99")

    ax.plot([2.69, 2.69], [2.53, 2.05], color="#C85A17", lw=1.4, zorder=2)
    _arrow(ax, 2.69, 2.05, 1.64, 2.05, color="#C85A17")
    ax.plot([1.42, 1.42], [1.83, 1.60], color="#C85A17", lw=1.4, zorder=2)

    _arrow(ax, 3.38, 1.60, 1.42, 0.83, color="#1D4E89")
    _arrow(ax, 1.42, 1.60, 3.38, 0.83, color="#C85A17")

    # Connector arrow between Left and Right panels
    ax.annotate("", xy=(6.10, 2.91), xytext=(5.50, 2.91),
                arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.4", color="#C85A17", lw=2.0))

    # Right Panel: Internal Structure of F(R_{i-1}, K_i)
    ax.text(8.52, 4.9, r"Internal Structure of $F(R_{i-1}, K_i)$", ha="center", va="center",
            fontsize=11, fontweight="bold", color="#112A46")
    f_bg = FancyBboxPatch((6.30, 0.24), 4.45, 4.42, boxstyle="round,pad=0.05,rounding_size=0.1",
                          facecolor="#FFFBF5", edgecolor="#C85A17", linewidth=1.4, zorder=1)
    ax.add_patch(f_bg)

    ax.text(8.52, 4.42, r"Input: $R_{i-1}$ (32 bits)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1D4E89")
    _arrow(ax, 8.52, 4.28, 8.52, 4.02, color="#1D4E89")

    _box(ax, 6.95, 3.35, 3.15, 0.62, "Expansion Permutation ($E$)", subtext=r"$32\text{ bits} \to 48\text{ bits}$", fc="#EEF4FA", ec="#1D4E89")
    _arrow(ax, 8.52, 3.33, 8.52, 2.96, color="#1D4E89")

    _box(ax, 7.20, 2.38, 2.65, 0.54, "Bitwise XOR with Subkey", subtext=r"$48\text{ bits} \oplus K_i\,(48\text{ bits})$", fc="#F4EFFA", ec="#5B3A99", text_color="#381E6B")
    _arrow(ax, 6.55, 2.65, 7.17, 2.65, color="#5B3A99")
    ax.text(6.50, 2.65, r"$K_i$", ha="right", va="center", fontsize=9, fontweight="bold", color="#5B3A99")
    _arrow(ax, 8.52, 2.36, 8.52, 1.98, color="#5B3A99")

    s_w = 0.43
    start_x = 6.56
    for idx in range(8):
        sx = start_x + idx * (s_w + 0.065)
        _box(ax, sx, 1.30, s_w, 0.64, f"$S_{idx+1}$", subtext=r"$6\to 4$", fc="#FDECEC", ec="#A61B1B", fontsize=8.8, text_color="#6E0E0E", subsize=7.2)
    _arrow(ax, 8.52, 1.28, 8.52, 0.96, color="#A61B1B")

    _box(ax, 6.95, 0.38, 3.15, 0.56, r"Permutation P-box ($32 \to 32$)", subtext="Non-adjacent bit diffusion", fc="#E6F4EA", ec="#1E6B3A", text_color="#134625")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_feistel_round.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_feistel_round.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


def draw_architecture_comparison() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 5.8), dpi=300)
    for ax in axes.ravel():
        ax.set_xlim(0, 11.2)
        ax.set_ylim(0, 4.0)
        ax.axis("off")

    # Panel A: FCNN
    ax = axes[0, 0]
    ax.set_title("(a) FCNN (Global Bitwise Receptive Field)", fontsize=10.5, fontweight="bold", color="#112A46")
    _box(ax, 0.2, 1.35, 2.35, 1.30, r"Input $[m \parallel c]$", subtext="128 bits (flat)", fc="#E6F4EA", ec="#1E6B3A", fontsize=8.8, subsize=7.6)
    _arrow(ax, 2.58, 2.00, 3.05, 2.00)
    _box(ax, 3.08, 1.35, 2.15, 1.30, "Dense (256)", subtext="ReLU (all bits)", fc="#EEF4FA", ec="#1D4E89", fontsize=8.8, subsize=7.6)
    _arrow(ax, 5.26, 2.00, 5.73, 2.00)
    _box(ax, 5.76, 1.35, 2.15, 1.30, "Dense (128)", subtext="ReLU", fc="#EEF4FA", ec="#1D4E89", fontsize=8.8, subsize=7.6)
    _arrow(ax, 7.94, 2.00, 8.41, 2.00)
    _box(ax, 8.44, 1.45, 2.30, 1.10, "Dense (2)", subtext="Logits / Softmax", fc="#FDECEC", ec="#A61B1B", fontsize=8.8, subsize=7.6)
    ax.text(5.6, 0.55, r"Connects every $m_i$ and $c_j$ simultaneously across the 64-bit gap",
            ha="center", fontsize=8.5, color="#1E6B3A", fontweight="bold")

    # Panel B: Naive CNN1D
    ax = axes[0, 1]
    ax.set_title("(b) Naive CNN1D (Single-Channel, Misaligned)", fontsize=10.5, fontweight="bold", color="#112A46")
    _box(ax, 0.15, 1.35, 2.35, 1.30, r"Input $(1 \times 128)$", subtext=r"$[m_{0..63} \parallel c_{0..63}]$", fc="#FDECEC", ec="#A61B1B", fontsize=8.6, subsize=7.5)
    _arrow(ax, 2.53, 2.00, 2.88, 2.00)
    _box(ax, 2.91, 1.35, 2.40, 1.30, "Conv1D (32, k=4)", subtext="ReLU + MaxPool(2)", fc="#FFF4E6", ec="#C85A17", fontsize=8.4, subsize=7.4)
    _arrow(ax, 5.34, 2.00, 5.69, 2.00)
    _box(ax, 5.72, 1.35, 2.40, 1.30, "Conv1D (64, k=4)", subtext="ReLU + MaxPool(2)", fc="#FFF4E6", ec="#C85A17", fontsize=8.4, subsize=7.4)
    _arrow(ax, 8.15, 2.00, 8.50, 2.00)
    _box(ax, 8.53, 1.35, 2.50, 1.30, "GlobalAvgPool", subtext="Pool(64) -> Linear(2)", fc="#EEF4FA", ec="#1D4E89", fontsize=8.4, subsize=7.4)
    ax.text(5.6, 0.55, r"$k=4$ misses the 64-bit $(m,c)$ offset and pooling discards bit alignment",
            ha="center", fontsize=8.5, color="#A61B1B", fontweight="bold")

    # Panel C: 2-Channel Gohr-style ResNet1D
    ax = axes[1, 0]
    ax.set_title("(c) 2-Channel ResNet1D (Gohr-Style, Bit-Aligned)", fontsize=10.5, fontweight="bold", color="#112A46")
    _box(ax, 0.15, 1.35, 2.35, 1.30, r"Input $(2 \times 64)$", subtext=r"Ch0: $m$, Ch1: $c$", fc="#E6F4EA", ec="#1E6B3A", fontsize=8.6, subsize=7.5)
    _arrow(ax, 2.53, 2.00, 2.88, 2.00)
    _box(ax, 2.91, 1.35, 2.40, 1.30, "Stem Conv (16, k=1)", subtext="BN + ReLU (no pool)", fc="#EEF4FA", ec="#1D4E89", fontsize=8.2, subsize=7.3)
    _arrow(ax, 5.34, 2.00, 5.69, 2.00)
    _box(ax, 5.72, 1.35, 2.40, 1.30, "2x ResBlock (k=3)", subtext="Conv-BN-ReLU + Skip", fc="#EEF4FA", ec="#1D4E89", fontsize=8.2, subsize=7.3)
    _arrow(ax, 8.15, 2.00, 8.50, 2.00)
    _box(ax, 8.53, 1.35, 2.50, 1.30, "Flat(1024) + FC", subtext="64 (BN+ReLU) -> 2", fc="#FDECEC", ec="#A61B1B", fontsize=8.4, subsize=7.3)
    ax.text(5.6, 0.55, r"Channel stacking aligns $(m_j, c_j)$ at spatial offset $0$ without pooling",
            ha="center", fontsize=8.5, color="#1E6B3A", fontweight="bold")

    # Panel D: Byte vs Nibble Transformer
    ax = axes[1, 1]
    ax.set_title(r"(d) Transformer (Byte $T=16$ vs. Nibble $T=32$)", fontsize=10.5, fontweight="bold", color="#112A46")
    _box(ax, 0.15, 1.35, 2.45, 1.30, r"Tokens ($T \times b$)", subtext="Byte: 16x8 | Nib: 32x4", fc="#F4EFFA", ec="#5B3A99", fontsize=8.5, subsize=7.3)
    _arrow(ax, 2.63, 2.00, 2.98, 2.00)
    _box(ax, 3.01, 1.35, 2.40, 1.30, "Linear + PosEmb", subtext=r"$d_{\mathrm{model}} = 32$", fc="#EEF4FA", ec="#1D4E89", fontsize=8.4, subsize=7.4)
    _arrow(ax, 5.44, 2.00, 5.79, 2.00)
    _box(ax, 5.82, 1.35, 2.50, 1.30, "Encoder Block", subtext="4-Head Attn + FFN(64)", fc="#EEF4FA", ec="#1D4E89", fontsize=8.4, subsize=7.3)
    _arrow(ax, 8.35, 2.00, 8.70, 2.00)
    _box(ax, 8.73, 1.35, 2.30, 1.30, "MeanPool", subtext="-> Linear (2)", fc="#FDECEC", ec="#A61B1B", fontsize=8.6, subsize=7.5)
    ax.text(5.6, 0.55, "Compares byte (8-bit) vs. S-box-aligned nibble (4-bit) token granularity",
            ha="center", fontsize=8.5, color="#5B3A99", fontweight="bold")

    fig.tight_layout(pad=1.2)
    fig.savefig(OUT_DIR / "fig3_architectures.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig3_architectures.pdf", format="pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    draw_des_pipeline()
    draw_feistel_round()
    draw_architecture_comparison()
    print("Diagrams updated in", OUT_DIR)
