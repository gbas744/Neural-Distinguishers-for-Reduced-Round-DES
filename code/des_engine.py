"""
Verified Vectorized Reduced-Round DES Engine (FIPS 46-3 Compliant).

Supports arbitrary round configurations r in {1, ..., 16} with unconditional
application of Initial Permutation (IP), final 32-bit swap, and Inverse Initial
Permutation (IP^-1). Supports both per-sample random keys (Random-Key setting)
and fixed key across samples (Fixed-Key setting).
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# FIPS 46-3 Standard DES Tables (1-indexed bit positions)
# ---------------------------------------------------------------------------
_IP = np.array([
    58, 50, 42, 34, 26, 18, 10, 2,
    60, 52, 44, 36, 28, 20, 12, 4,
    62, 54, 46, 38, 30, 22, 14, 6,
    64, 56, 48, 40, 32, 24, 16, 8,
    57, 49, 41, 33, 25, 17,  9, 1,
    59, 51, 43, 35, 27, 19, 11, 3,
    61, 53, 45, 37, 29, 21, 13, 5,
    63, 55, 47, 39, 31, 23, 15, 7,
], dtype=np.int64) - 1

_IP_INV = np.array([
    40, 8, 48, 16, 56, 24, 64, 32,
    39, 7, 47, 15, 55, 23, 63, 31,
    38, 6, 46, 14, 54, 22, 62, 30,
    37, 5, 45, 13, 53, 21, 61, 29,
    36, 4, 44, 12, 52, 20, 60, 28,
    35, 3, 43, 11, 51, 19, 59, 27,
    34, 2, 42, 10, 50, 18, 58, 26,
    33, 1, 41,  9, 49, 17, 57, 25,
], dtype=np.int64) - 1

_E = np.array([
    32,  1,  2,  3,  4,  5,
     4,  5,  6,  7,  8,  9,
     8,  9, 10, 11, 12, 13,
    12, 13, 14, 15, 16, 17,
    16, 17, 18, 19, 20, 21,
    20, 21, 22, 23, 24, 25,
    24, 25, 26, 27, 28, 29,
    28, 29, 30, 31, 32,  1,
], dtype=np.int64) - 1

_P = np.array([
    16,  7, 20, 21, 29, 12, 28, 17,
     1, 15, 23, 26,  5, 18, 31, 10,
     2,  8, 24, 14, 32, 27,  3,  9,
    19, 13, 30,  6, 22, 11,  4, 25,
], dtype=np.int64) - 1

_PC1 = np.array([
    57, 49, 41, 33, 25, 17,  9,
     1, 58, 50, 42, 34, 26, 18,
    10,  2, 59, 51, 43, 35, 27,
    19, 11,  3, 60, 52, 44, 36,
    63, 55, 47, 39, 31, 23, 15,
     7, 62, 54, 46, 38, 30, 22,
    14,  6, 61, 53, 45, 37, 29,
    21, 13,  5, 28, 20, 12,  4,
], dtype=np.int64) - 1

_PC2 = np.array([
    14, 17, 11, 24,  1,  5,  3, 28,
    15,  6, 21, 10, 23, 19, 12,  4,
    26,  8, 16,  7, 27, 20, 13,  2,
    41, 52, 31, 37, 47, 55, 30, 40,
    51, 45, 33, 48, 44, 49, 39, 56,
    34, 53, 46, 42, 50, 36, 29, 32,
], dtype=np.int64) - 1

_SHIFTS = [1, 1, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 2, 2, 1]

_S_BOXES = np.array([
    # S1
    [
        [14, 4, 13, 1, 2, 15, 11, 8, 3, 10, 6, 12, 5, 9, 0, 7],
        [0, 15, 7, 4, 14, 2, 13, 1, 10, 6, 12, 11, 9, 5, 3, 8],
        [4, 1, 14, 8, 13, 6, 2, 11, 15, 12, 9, 7, 3, 10, 5, 0],
        [15, 12, 8, 2, 4, 9, 1, 7, 5, 11, 3, 14, 10, 0, 6, 13],
    ],
    # S2
    [
        [15, 1, 8, 14, 6, 11, 3, 4, 9, 7, 2, 13, 12, 0, 5, 10],
        [3, 13, 4, 7, 15, 2, 8, 14, 12, 0, 1, 10, 6, 9, 11, 5],
        [0, 14, 7, 11, 10, 4, 13, 1, 5, 8, 12, 6, 9, 3, 2, 15],
        [13, 8, 10, 1, 3, 15, 4, 2, 11, 6, 7, 12, 0, 5, 14, 9],
    ],
    # S3
    [
        [10, 0, 9, 14, 6, 3, 15, 5, 1, 13, 12, 7, 11, 4, 2, 8],
        [13, 7, 0, 9, 3, 4, 6, 10, 2, 8, 5, 14, 12, 11, 15, 1],
        [13, 6, 4, 9, 8, 15, 3, 0, 11, 1, 2, 12, 5, 10, 14, 7],
        [1, 10, 13, 0, 6, 9, 8, 7, 4, 15, 14, 3, 11, 5, 2, 12],
    ],
    # S4
    [
        [7, 13, 14, 3, 0, 6, 9, 10, 1, 2, 8, 5, 11, 12, 4, 15],
        [13, 8, 11, 5, 6, 15, 0, 3, 4, 7, 2, 12, 1, 10, 14, 9],
        [10, 6, 9, 0, 12, 11, 7, 13, 15, 1, 3, 14, 5, 2, 8, 4],
        [3, 15, 0, 6, 10, 1, 13, 8, 9, 4, 5, 11, 12, 7, 2, 14],
    ],
    # S5
    [
        [2, 12, 4, 1, 7, 10, 11, 6, 8, 5, 3, 15, 13, 0, 14, 9],
        [14, 11, 2, 12, 4, 7, 13, 1, 5, 0, 15, 10, 3, 9, 8, 6],
        [4, 2, 1, 11, 10, 13, 7, 8, 15, 9, 12, 5, 6, 3, 0, 14],
        [11, 8, 12, 7, 1, 14, 2, 13, 6, 15, 0, 9, 10, 4, 5, 3],
    ],
    # S6
    [
        [12, 1, 10, 15, 9, 2, 6, 8, 0, 13, 3, 4, 14, 7, 5, 11],
        [10, 15, 4, 2, 7, 12, 9, 5, 6, 1, 13, 14, 0, 11, 3, 8],
        [9, 14, 15, 5, 2, 8, 12, 3, 7, 0, 4, 10, 1, 13, 11, 6],
        [4, 3, 2, 12, 9, 5, 15, 10, 11, 14, 1, 7, 6, 0, 8, 13],
    ],
    # S7
    [
        [4, 11, 2, 14, 15, 0, 8, 13, 3, 12, 9, 7, 5, 10, 6, 1],
        [13, 0, 11, 7, 4, 9, 1, 10, 14, 3, 5, 12, 2, 15, 8, 6],
        [1, 4, 11, 13, 12, 3, 7, 14, 10, 15, 6, 8, 0, 5, 9, 2],
        [6, 11, 13, 8, 1, 4, 10, 7, 9, 5, 0, 15, 14, 2, 3, 12],
    ],
    # S8
    [
        [13, 2, 8, 4, 6, 15, 11, 1, 10, 9, 3, 14, 5, 0, 12, 7],
        [1, 15, 13, 8, 10, 3, 7, 4, 12, 5, 6, 11, 0, 14, 9, 2],
        [7, 11, 4, 1, 9, 12, 14, 2, 0, 6, 10, 13, 15, 3, 5, 8],
        [2, 1, 14, 7, 4, 10, 8, 13, 15, 12, 9, 0, 3, 5, 6, 11],
    ],
], dtype=np.uint8)

# Precompute 4-bit binary table for S-box values 0..15
_NIBBLE_BITS = np.array([
    [(v >> 3) & 1, (v >> 2) & 1, (v >> 1) & 1, v & 1]
    for v in range(16)
], dtype=np.uint8)


def bytes_to_bits(arr: np.ndarray) -> np.ndarray:
    """Convert uint8 array of shape (N, 8) to bit array of shape (N, 64)."""
    return np.unpackbits(arr, axis=-1)


def bits_to_bytes(bits: np.ndarray) -> np.ndarray:
    """Convert bit array of shape (N, 64) to uint8 array of shape (N, 8)."""
    return np.packbits(bits, axis=-1)


def generate_subkeys_bits(key_bits: np.ndarray) -> np.ndarray:
    """
    Generate 16 48-bit round subkeys for a batch of 64-bit keys.

    Args:
        key_bits: uint8 array of shape (N, 64) with elements in {0, 1}.
    Returns:
        subkeys: uint8 array of shape (N, 16, 48).
    """
    kp = key_bits[:, _PC1]  # (N, 56)
    C = kp[:, :28].copy()
    D = kp[:, 28:].copy()
    N = key_bits.shape[0]
    subkeys = np.empty((N, 16, 48), dtype=np.uint8)
    for rnd, shift in enumerate(_SHIFTS):
        C = np.roll(C, -shift, axis=1)
        D = np.roll(D, -shift, axis=1)
        CD = np.concatenate([C, D], axis=1)
        subkeys[:, rnd, :] = CD[:, _PC2]
    return subkeys


def _feistel_f(R: np.ndarray, subkey: np.ndarray) -> np.ndarray:
    """Vectorized DES round function F(R, K_i)."""
    expanded = R[:, _E] ^ subkey  # (N, 48)
    blocks = expanded.reshape(-1, 8, 6)
    rows = (blocks[:, :, 0] << 1) | blocks[:, :, 5]
    cols = (
        (blocks[:, :, 1] << 3)
        | (blocks[:, :, 2] << 2)
        | (blocks[:, :, 3] << 1)
        | blocks[:, :, 4]
    )
    box_idx = np.arange(8)[None, :]
    s_vals = _S_BOXES[box_idx, rows, cols]  # (N, 8)
    s_bits = _NIBBLE_BITS[s_vals].reshape(-1, 32)  # (N, 32)
    return s_bits[:, _P]


def des_encrypt_bits(
    pt_bits: np.ndarray,
    key_bits: np.ndarray,
    rounds: int = 16,
) -> np.ndarray:
    """
    Encrypt batch of 64-bit plaintexts using r-round DES.

    Args:
        pt_bits: uint8 array of shape (N, 64)
        key_bits: uint8 array of shape (N, 64) or (1, 64)
        rounds: integer in [1, 16]
    Returns:
        ct_bits: uint8 array of shape (N, 64)
    """
    if not (1 <= rounds <= 16):
        raise ValueError(f"rounds must be in 1..16, got {rounds}")

    subkeys = generate_subkeys_bits(key_bits)  # (N or 1, 16, 48)
    state = pt_bits[:, _IP]
    L = state[:, :32]
    R = state[:, 32:]

    for r in range(rounds):
        sk = subkeys[:, r, :]
        L, R = R, L ^ _feistel_f(R, sk)

    preoutput = np.concatenate([R, L], axis=1)
    return preoutput[:, _IP_INV]


def des_encrypt_bytes(
    pt_bytes: np.ndarray,
    key_bytes: np.ndarray,
    rounds: int = 16,
) -> np.ndarray:
    """Byte-level wrapper around des_encrypt_bits."""
    pt_bits = bytes_to_bits(pt_bytes)
    key_bits = bytes_to_bits(key_bytes)
    ct_bits = des_encrypt_bits(pt_bits, key_bits, rounds=rounds)
    return bits_to_bytes(ct_bits)


def verify_against_cryptography(n_tests: int = 10_000, seed: int = 2025) -> None:
    """Verify 16-round DES outputs against cryptography's TripleDES(k, k, k)."""
    from cryptography.hazmat.decrepit.ciphers.algorithms import TripleDES
    from cryptography.hazmat.primitives.ciphers import Cipher, modes

    rng = np.random.default_rng(seed)
    pts = rng.integers(0, 256, size=(n_tests, 8), dtype=np.uint8)
    keys = rng.integers(0, 256, size=(n_tests, 8), dtype=np.uint8)
    cts_vec = des_encrypt_bytes(pts, keys, rounds=16)

    for i in range(n_tests):
        k_bytes = keys[i].tobytes()
        p_bytes = pts[i].tobytes()
        cipher = Cipher(TripleDES(k_bytes), modes.ECB())
        enc = cipher.encryptor()
        ref = enc.update(p_bytes) + enc.finalize()
        if cts_vec[i].tobytes() != ref:
            raise AssertionError(f"Mismatch at index {i}: {cts_vec[i].tobytes().hex()} != {ref.hex()}")

    # Also verify specific test vector from original manuscript
    pt_tv = np.frombuffer(bytes.fromhex("07e019feef63cb61"), dtype=np.uint8)[None, :]
    key_tv = np.frombuffer(bytes.fromhex("db978d7266c994fe"), dtype=np.uint8)[None, :]
    ct_tv = des_encrypt_bytes(pt_tv, key_tv, rounds=16)[0].tobytes().hex()
    assert ct_tv == "5997ff4b5be59e54", f"Test vector mismatch: {ct_tv}"
    print(f"Verified {n_tests} random (pt, key) pairs + standard test vector (ct={ct_tv}): 100% match.")


if __name__ == "__main__":
    verify_against_cryptography()
