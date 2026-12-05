"""
Generate clean Springer LaTeX tables directly from saved JSON experiment results.
Eliminates manual transcription errors between experiments and manuscript tables.
"""

from __future__ import annotations

import json
from pathlib import Path

RES_DIR = Path(__file__).resolve().parent / "results"


def fmt_pval(p: float) -> str:
    if p < 1e-100:
        return "$<10^{-100}$"
    if p < 1e-4:
        exp = int(f"{p:.1e}".split("e")[1])
        mant = float(f"{p:.1e}".split("e")[0])
        return f"${mant:.1f}\\times 10^{{{exp}}}$"
    return f"{p:.4f}"


def generate_all_tables() -> str:
    res_rand = json.loads((RES_DIR / "round_sweep_random_key.json").read_text())
    res_fixed = json.loads((RES_DIR / "round_sweep_fixed_key.json").read_text())
    scale_rand = json.loads((RES_DIR / "data_scaling_random_key.json").read_text())
    scale_fixed = json.loads((RES_DIR / "data_scaling_fixed_key.json").read_text())
    classical = json.loads((RES_DIR / "classical_baselines.json").read_text())

    out = []

    # 1. Main Round Sweep Summary (Random-Key & Fixed-Key)
    models = [
        ("FCNN", "FCNN"),
        ("CNN1D", "CNN1D (Naive)"),
        ("ResNet1D", "ResNet1D (2-Ch)"),
        ("Transformer-Byte", "Trans.-Byte ($T{=}16$)"),
        ("Transformer-Nibble", "Trans.-Nibble ($T{=}32$)"),
        ("LogisticRegression", "Logistic Reg."),
        ("XGBoost", "XGBoost"),
        ("LightGBM", "LightGBM"),
    ]
    rounds = ["1", "2", "3", "4", "5", "6", "7", "8", "16"]

    for title, tag, data in [
        ("Random-Key Setting", "tab:sweep_random", res_rand),
        ("Fixed-Key Setting", "tab:sweep_fixed", res_fixed),
    ]:
        out.append(f"% --- {title} ---")
        out.append("\\begin{sidewaystable}")
        out.append("\\footnotesize")
        out.append("\\setlength{\\tabcolsep}{3.5pt}")
        out.append(f"\\caption{{Classification Accuracy (Mean $\\pm$ SD across 5 seeds, $n=20{{,}}000$) in the {title}. Bold marks highest mean accuracy per round; $^\\dagger$ indicates pooled binomial $p < 0.001$ ($n_{{\\text{{pool}}}}=20{{,}}000$).}}\\label{{{tag}}}")
        out.append("\\begin{tabular*}{\\textheight}{@{\\extracolsep\\fill}l" + "c" * len(rounds) + "}")
        out.append("\\toprule")
        out.append("Model & " + " & ".join(f"$r={r}$" for r in rounds) + " \\\\")
        out.append("\\midrule")
        best_per_r = {r: max(data[m][r]["acc_mean"] for m, _ in models) for r in rounds}
        for m_key, m_lbl in models:
            cells = []
            for r in rounds:
                d = data[m_key][r]
                val_str = f"{d['acc_mean']:.4f}$\\pm${d['acc_std']:.4f}"
                if d["acc_mean"] == best_per_r[r]:
                    val_str = f"\\textbf{{{val_str}}}"
                if d["significant_001"]:
                    val_str += "$^\\dagger$"
                cells.append(val_str)
            out.append(f"{m_lbl} & " + " & ".join(cells) + " \\\\")
        out.append("\\botrule")
        out.append("\\end{tabular*}")
        out.append("\\end{sidewaystable}\n")

    # 2. Detailed r=1,2,3 Table (Acc, AUC, F1, p-value)
    out.append("% --- Detailed r=1,2,3 Random vs Fixed ---")
    out.append("\\begin{table}[t]")
    out.append("\\footnotesize")
    out.append("\\setlength{\\tabcolsep}{4pt}")
    out.append("\\caption{Detailed Performance at the Transition Boundary ($r \\in \\{1, 2, 3\\}$, $n=20{{,}}000$, 5 seeds). Pooled $p$-value tests $H_0: \\mathrm{Acc}=0.50$ over $20{{,}}000$ independent test blocks.}\\label{tab:transition}")
    out.append("\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}llcccc@{}}")
    out.append("\\toprule")
    out.append("Setting & Model & $r=1$ Acc (AUC) & $r=1$ $p$-value & $r=2$ Acc (AUC) & $r=3$ Acc (AUC) \\\\")
    out.append("\\midrule")
    for setting_lbl, data in [("Random-Key", res_rand), ("Fixed-Key", res_fixed)]:
        for m_key, m_lbl in models:
            d1, d2, d3 = data[m_key]["1"], data[m_key]["2"], data[m_key]["3"]
            c1 = f"{d1['acc_mean']:.4f} ({d1['auc_mean']:.4f})"
            p1 = fmt_pval(d1["pooled_p_value"])
            c2 = f"{d2['acc_mean']:.4f} ({d2['auc_mean']:.4f})"
            c3 = f"{d3['acc_mean']:.4f} ({d3['auc_mean']:.4f})"
            out.append(f"{setting_lbl} & {m_lbl} & {c1} & {p1} & {c2} & {c3} \\\\")
        if setting_lbl == "Random-Key":
            out.append("\\midrule")
    out.append("\\botrule")
    out.append("\\end{tabular*}")
    out.append("\\end{table}\n")

    # 3. Data Scaling Table (4k -> 500k)
    sizes = [("4000", "4k"), ("20000", "20k"), ("100000", "100k"), ("500000", "500k")]
    scale_models = [
        ("FCNN", "FCNN"),
        ("CNN1D", "CNN1D (Naive)"),
        ("ResNet1D", "ResNet1D (2-Ch)"),
        ("Transformer-Byte", "Trans.-Byte"),
        ("Transformer-Nibble", "Trans.-Nibble"),
        ("XGBoost", "XGBoost"),
        ("LightGBM", "LightGBM"),
    ]
    out.append("% --- Data Scaling Table ---")
    out.append("\\begin{table}[t]")
    out.append("\\footnotesize")
    out.append("\\setlength{\\tabcolsep}{4pt}")
    out.append("\\caption{Dataset Scaling Analysis ($n \\in \\{4\\text{k}, 20\\text{k}, 100\\text{k}, 500\\text{k}\\}$, 3 seeds) at $r \\in \\{1, 2, 3\\}$ for Random-Key and Fixed-Key Settings (Accuracy Mean).}\\label{tab:scaling}")
    out.append("\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}llcccccc@{}}")
    out.append("\\toprule")
    out.append(" & & \\multicolumn{3}{c}{Random-Key Accuracy} & \\multicolumn{3}{c}{Fixed-Key Accuracy} \\\\")
    out.append("\\cmidrule{3-5}\\cmidrule{6-8}")
    out.append("Model & $n$ & $r=1$ & $r=2$ & $r=3$ & $r=1$ & $r=2$ & $r=3$ \\\\")
    out.append("\\midrule")
    for m_key, m_lbl in scale_models:
        for s_idx, (s_key, s_lbl) in enumerate(sizes):
            lbl_col = m_lbl if s_idx == 0 else ""
            vals = [
                f"{scale_rand[s_key][r][m_key]['acc_mean']:.4f}" for r in ["1", "2", "3"]
            ] + [
                f"{scale_fixed[s_key][r][m_key]['acc_mean']:.4f}" for r in ["1", "2", "3"]
            ]
            out.append(f"{lbl_col} & {s_lbl} & " + " & ".join(vals) + " \\\\")
        out.append("\\midrule")
    out[-1] = "\\botrule"
    out.append("\\end{tabular*}")
    out.append("\\end{table}\n")

    # 4. Classical Baselines Table (SAC, BIC, Bitwise Correlation, NIST STS)
    out.append("% --- Classical Baselines ---")
    out.append("\\begin{table}[t]")
    out.append("\\footnotesize")
    out.append("\\setlength{\\tabcolsep}{4pt}")
    out.append("\\caption{Classical Cryptographic and Statistical Baselines Across Reduced-Round DES ($r \\in \\{1, 2, 3, 4, 5, 6, 7, 8, 16\\}$).}\\label{tab:classical}")
    out.append("\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}ccccccc@{}}")
    out.append("\\toprule")
    out.append("$r$ & Mean $\\Delta H$ (bits) & SAC Mean Dev. & BIC Max $|\\rho|$ & KPA Max Bias & KPA Top-32 Acc & NIST STS ($c$ / $m\\oplus c$) \\\\")
    out.append("\\midrule")
    for r in rounds:
        sb = classical["sac_bic"][r]
        bc = classical["bitwise_corr_random_key"][r]
        nr = classical["nist_sts"][r]
        sts_c = "Pass" if nr["ct_random_key"]["all_pass_001"] else "Fail"
        sts_x = "Pass" if nr["xor_mc_random_key"]["all_pass_001"] else "Fail"
        out.append(
            f"{r} & {sb['mean_hamming_diff']:.2f} & {sb['sac_mean_abs_dev']:.4f} & "
            f"{sb['bic_max_abs_corr']:.4f} & {bc['max_bit_bias']:.4f} & "
            f"{bc['top32_pair_acc']:.4f} & {sts_c} / {sts_x} \\\\"
        )
    out.append("\\botrule")
    out.append("\\end{tabular*}")
    out.append("\\end{table}\n")

    # 5. Controlled 2x2 Architecture Ablation (if present)
    abl_path = RES_DIR / "ablation_cnn_resnet.json"
    if abl_path.exists():
        abl = json.loads(abl_path.read_text())
        abl_rows = [
            ("CNN1D", "Naive CNN1D (1-Ch $[m\\parallel c]$, MaxPool + GAP)"),
            ("CNN1D-Flatten", "CNN1D-Flatten (1-Ch $[m\\parallel c]$, MaxPool + Flat(1856))"),
            ("ResNet1D-GAP", "ResNet1D-GAP (2-Ch $(m, c)$, $k=1$ Stem + GAP)"),
            ("ResNet1D", "ResNet1D (2-Ch $(m, c)$, $k=1$ Stem + Flat(1024))"),
        ]
        out.append("% --- 2x2 Architecture Ablation ---")
        out.append("\\begin{table}[t]")
        out.append("\\footnotesize")
        out.append("\\caption{Controlled $2\\times 2$ Architectural Ablation at $r=1$ (Random-Key, 5 Seeds): Input Alignment vs.\\ Classifier Head Pooling Across $n=4{,}000$ and $n=20{,}000$.}\\label{tab:ablation}")
        out.append("\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lcccc@{}}")
        out.append("\\toprule")
        out.append("Architecture Variant & Params & $n=4{,}000$ Acc (AUC) & $n=20{,}000$ Acc (AUC) & $n=20{,}000$ $p$-value \\\\")
        out.append("\\midrule")
        for k, lbl in abl_rows:
            d4 = abl["4000"][k]
            d20 = abl["20000"][k]
            c4 = f"{d4['acc_mean']:.4f}$\\pm${d4['acc_std']:.4f} ({d4['auc_mean']:.4f})"
            c20 = f"{d20['acc_mean']:.4f}$\\pm${d20['acc_std']:.4f} ({d20['auc_mean']:.4f})"
            p20 = fmt_pval(d20["pooled_p_value"])
            out.append(f"{lbl} & {d20['params']:,} & {c4} & {c20} & {p20} \\\\")
        out.append("\\botrule")
        out.append("\\end{tabular*}")
        out.append("\\end{table}\n")

    return "\n".join(out)


if __name__ == "__main__":
    tex = generate_all_tables()
    out_path = RES_DIR / "generated_tables.tex"
    out_path.write_text(tex)
    print("Generated LaTeX tables at", out_path)
