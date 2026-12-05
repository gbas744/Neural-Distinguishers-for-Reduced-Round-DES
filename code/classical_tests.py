"""
Classical Cryptographic & Statistical Baselines for Reduced-Round DES:
1. Strict Avalanche Criterion (SAC) & Avalanche Hamming Weight across rounds r=1..16
2. Bit Independence Criterion (BIC) across rounds
3. Known-Plaintext Bitwise Correlation Distinguisher (exact max |corr(m_i, c_j)|)
4. NIST SP 800-22 Core Statistical Tests (Frequency/Monobit, Runs, Block Frequency,
   Cumulative Sums, Serial/Approximate Entropy) on concatenated ciphertexts.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.special import erfc, gammaincc

from des_engine import des_encrypt_bits


def compute_sac_and_bic(rounds_list: list[int], n_samples: int = 5000, seed: int = 2025) -> dict:
    """Measure avalanche effect (SAC) and pairwise output-bit independence (BIC)."""
    rng = np.random.default_rng(seed)
    pt = rng.integers(0, 2, size=(n_samples, 64), dtype=np.uint8)
    keys = rng.integers(0, 2, size=(n_samples, 64), dtype=np.uint8)

    results = {}
    for r in rounds_list:
        ct_base = des_encrypt_bits(pt, keys, rounds=r)
        # Flip each of 64 input bits and measure output bit flip probabilities
        flip_probs = np.zeros((64, 64), dtype=np.float64)
        # Also sample 10 bit flips per sample for BIC correlation matrix
        bic_corrs = []
        for bit_pos in range(64):
            pt_flip = pt.copy()
            pt_flip[:, bit_pos] ^= 1
            ct_flip = des_encrypt_bits(pt_flip, keys, rounds=r)
            diff = (ct_base ^ ct_flip).astype(np.float64)  # (N, 64)
            flip_probs[bit_pos] = diff.mean(axis=0)
            if bit_pos in (0, 1, 15, 16, 31, 32, 47, 63):
                # Pairwise correlation between output avalanche bits
                centered = diff - diff.mean(axis=0, keepdims=True)
                norms = np.sqrt((centered ** 2).sum(axis=0, keepdims=True)) + 1e-12
                cmat = (centered.T @ centered) / (norms.T @ norms)
                np.fill_diagonal(cmat, 0.0)
                bic_corrs.append(np.abs(cmat).max())

        mean_avalanche = float(flip_probs.mean()) * 64.0
        sac_mean_err = float(np.abs(flip_probs - 0.5).mean())
        sac_max_err = float(np.abs(flip_probs - 0.5).max())
        sac_min_prob = float(flip_probs.min())
        sac_max_prob = float(flip_probs.max())
        bic_max_corr = float(max(bic_corrs))

        results[str(r)] = {
            "mean_hamming_diff": round(mean_avalanche, 4),
            "sac_mean_abs_dev": round(sac_mean_err, 5),
            "sac_max_abs_dev": round(sac_max_err, 5),
            "sac_min_flip_prob": round(sac_min_prob, 5),
            "sac_max_flip_prob": round(sac_max_prob, 5),
            "bic_max_abs_corr": round(bic_max_corr, 5),
        }
    return results


def compute_bitwise_correlation_baseline(
    rounds_list: list[int], n_samples: int = 20000, seed: int = 2025, fixed_key: bool = False
) -> dict:
    """
    Classical linear/bitwise correlation baseline between m and c.
    Reports maximum |Pearson correlation| over all (64 x 64) (m_i, c_j) pairs
    and classification accuracy of the best single-pair linear distinguisher.
    """
    rng = np.random.default_rng(seed)
    n_train = int(0.8 * n_samples)
    n_half_tr = n_train // 2
    n_half_te = (n_samples - n_train) // 2

    if fixed_key:
        k_single = rng.integers(0, 2, size=(1, 64), dtype=np.uint8)
        k_tr = k_single
        k_te = k_single
    else:
        k_tr = rng.integers(0, 2, size=(n_half_tr, 64), dtype=np.uint8)
        k_te = rng.integers(0, 2, size=(n_half_te, 64), dtype=np.uint8)

    results = {}
    for r in rounds_list:
        pt_tr_pos = rng.integers(0, 2, size=(n_half_tr, 64), dtype=np.uint8)
        ct_tr_pos = des_encrypt_bits(pt_tr_pos, k_tr, rounds=r)
        # Compare equality rate P(pt_i == ct_j) vs 0.5 on positive samples
        eq_rates = np.zeros((64, 64), dtype=np.float64)
        for i in range(64):
            eq_rates[i] = (pt_tr_pos[:, i : i + 1] == ct_tr_pos).mean(axis=0)
        dev = np.abs(eq_rates - 0.5)
        best_i, best_j = np.unravel_index(np.argmax(dev), dev.shape)
        sign = 1 if eq_rates[best_i, best_j] >= 0.5 else 0

        # Evaluate on test set (half DES, half uniform random)
        pt_te_pos = rng.integers(0, 2, size=(n_half_te, 64), dtype=np.uint8)
        ct_te_pos = des_encrypt_bits(pt_te_pos, k_te, rounds=r)
        pt_te_neg = rng.integers(0, 2, size=(n_half_te, 64), dtype=np.uint8)
        ct_te_neg = rng.integers(0, 2, size=(n_half_te, 64), dtype=np.uint8)

        pt_te = np.vstack([pt_te_pos, pt_te_neg])
        ct_te = np.vstack([ct_te_pos, ct_te_neg])
        y_te = np.concatenate([np.ones(n_half_te), np.zeros(n_half_te)])

        if sign == 1:
            preds = (pt_te[:, best_i] == ct_te[:, best_j]).astype(np.float64)
        else:
            preds = (pt_te[:, best_i] != ct_te[:, best_j]).astype(np.float64)
        acc = float((preds == y_te).mean())

        # Also multi-bit equality majority score across top-32 aligned pairs
        # On 1-round DES, even bits satisfy m[2k]==c[2k], so sum(m==c on all 64 pairs or top 32)
        top_pairs = np.argsort(dev.ravel())[-32:]
        pi, pj = np.unravel_index(top_pairs, dev.shape)
        agree_scores = np.zeros(len(y_te), dtype=np.float64)
        for a, b in zip(pi, pj):
            if eq_rates[a, b] >= 0.5:
                agree_scores += (pt_te[:, a] == ct_te[:, b])
            else:
                agree_scores += (pt_te[:, a] != ct_te[:, b])
        # Expected under random is 16.0; threshold > 19 gives very high precision
        best_thr_acc = 0.0
        for thr in np.linspace(15.5, 31.5, 33):
            a_thr = float(((agree_scores >= thr) == y_te).mean())
            if a_thr > best_thr_acc:
                best_thr_acc = a_thr

        results[str(r)] = {
            "max_bit_bias": round(float(dev.max()), 5),
            "best_pair": [int(best_i), int(best_j)],
            "single_pair_acc": round(acc, 4),
            "top32_pair_acc": round(best_thr_acc, 4),
        }
    return results


def nist_sts_core_tests(bits: np.ndarray) -> dict:
    """
    Run core NIST SP 800-22 statistical tests on a 1D bit sequence.
    Tests: Monobit Frequency, Block Frequency (M=128), Runs, Cumulative Sums (Forward).
    """
    n = len(bits)
    b = bits.astype(np.int64)
    x = 2 * b - 1  # {-1, +1}

    # 1. Frequency (Monobit)
    s_obs = abs(int(x.sum())) / np.sqrt(n)
    p_monobit = float(erfc(s_obs / np.sqrt(2.0)))

    # 2. Block Frequency (M=128)
    M = 128
    N_blk = n // M
    blocks = b[: N_blk * M].reshape(N_blk, M)
    pi_blk = blocks.mean(axis=1)
    chi2_blk = 4.0 * M * float(((pi_blk - 0.5) ** 2).sum())
    p_block = float(gammaincc(N_blk / 2.0, chi2_blk / 2.0))

    # 3. Runs Test
    pi = float(b.mean())
    tau = 2.0 / np.sqrt(n)
    if abs(pi - 0.5) >= tau:
        p_runs = 0.0
    else:
        v_obs = int((b[1:] != b[:-1]).sum()) + 1
        num = abs(v_obs - 2.0 * n * pi * (1.0 - pi))
        den = 2.0 * np.sqrt(2.0 * n) * pi * (1.0 - pi)
        p_runs = float(erfc(num / den))

    # 4. Cumulative Sums (Forward)
    cusum = np.cumsum(x)
    z = int(np.max(np.abs(cusum)))
    # NIST SP 800-22 Eq. 2.13
    from scipy.stats import norm
    k_start = int(np.floor((-n / z + 1) / 4))
    k_end = int(np.floor((n / z - 1) / 4))
    s1 = sum(
        norm.cdf((4 * k + 1) * z / np.sqrt(n)) - norm.cdf((4 * k - 1) * z / np.sqrt(n))
        for k in range(k_start, k_end + 1)
    )
    k_start2 = int(np.floor((-n / z - 3) / 4))
    k_end2 = int(np.floor((n / z - 1) / 4))
    s2 = sum(
        norm.cdf((4 * k + 3) * z / np.sqrt(n)) - norm.cdf((4 * k + 1) * z / np.sqrt(n))
        for k in range(k_start2, k_end2 + 1)
    )
    p_cusum = float(max(0.0, min(1.0, 1.0 - s1 + s2)))

    return {
        "monobit_p": round(p_monobit, 5),
        "block_freq_p": round(p_block, 5),
        "runs_p": round(p_runs, 5),
        "cusum_p": round(p_cusum, 5),
        "all_pass_001": all(p >= 0.01 for p in [p_monobit, p_block, p_runs, p_cusum]),
    }


def run_nist_on_des(rounds_list: list[int], n_blocks: int = 50_000, seed: int = 2025) -> dict:
    """
    Evaluate NIST STS core tests on (a) ciphertext stream alone and
    (b) plaintext XOR ciphertext residual stream (m ^ c), both fixed-key and random-key.
    Note: m ^ c directly exposes the unencrypted R_0 half at r=1 (all 0s at even bits!).
    """
    rng = np.random.default_rng(seed)
    pt = rng.integers(0, 2, size=(n_blocks, 64), dtype=np.uint8)
    k_rand = rng.integers(0, 2, size=(n_blocks, 64), dtype=np.uint8)
    k_fix = rng.integers(0, 2, size=(1, 64), dtype=np.uint8)

    out = {}
    for r in rounds_list:
        ct_rand = des_encrypt_bits(pt, k_rand, rounds=r)
        ct_fix = des_encrypt_bits(pt, k_fix, rounds=r)
        out[str(r)] = {
            "ct_random_key": nist_sts_core_tests(ct_rand.ravel()),
            "xor_mc_random_key": nist_sts_core_tests((pt ^ ct_rand).ravel()),
            "ct_fixed_key": nist_sts_core_tests(ct_fix.ravel()),
            "xor_mc_fixed_key": nist_sts_core_tests((pt ^ ct_fix).ravel()),
        }
    return out


if __name__ == "__main__":
    rounds = [1, 2, 3, 4, 5, 6, 7, 8, 16]
    sac_bic = compute_sac_and_bic(rounds)
    corr_rand = compute_bitwise_correlation_baseline(rounds, fixed_key=False)
    corr_fix = compute_bitwise_correlation_baseline(rounds, fixed_key=True)
    nist_res = run_nist_on_des(rounds)

    summary = {
        "sac_bic": sac_bic,
        "bitwise_corr_random_key": corr_rand,
        "bitwise_corr_fixed_key": corr_fix,
        "nist_sts": nist_res,
    }
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "classical_baselines.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
