"""
Sparsity pattern generators for SIGMA simulation.

Supported patterns:
  - random_unstructured_sparsity : random mask at element level (default for most tests)
  - block_sparsity               : structured block sparsity (e.g., N:M sparsity)
  - apply_sparsity_to_matrix     : apply any pattern to an existing SparseMatrix
  - slow_sparsification_schedule : reproduce paper's slow pruning schedule
                                   (sparsity increases from 0 → target over N steps)
"""

from __future__ import annotations

import numpy as np
from typing import Optional, Tuple
from ..core.matrix import SparseMatrix, BitmapMatrix


def random_unstructured_sparsity(
    M: int,
    N: int,
    sparsity: float,
    seed: Optional[int] = None,
    dtype: np.dtype = np.float32,
) -> SparseMatrix:
    """
    Random unstructured sparse matrix.
    Each element is independently zero with probability `sparsity`.
    """
    rng = np.random.default_rng(seed)
    values = rng.standard_normal((M, N)).astype(dtype)
    mask   = (rng.random((M, N)) >= sparsity).astype(np.float32)
    values = values * mask
    return SparseMatrix(M, N, sparsity=sparsity, values=values)


def block_sparsity(
    M: int,
    N: int,
    sparsity: float,
    block_size: Tuple[int, int] = (4, 4),
    seed: Optional[int] = None,
    dtype: np.dtype = np.float32,
) -> SparseMatrix:
    """
    Structured block sparsity: entire blocks of `block_size` are zeroed out.
    """
    bm, bn = block_size
    rng = np.random.default_rng(seed)
    values = rng.standard_normal((M, N)).astype(dtype)

    n_blocks_m = (M + bm - 1) // bm
    n_blocks_n = (N + bn - 1) // bn
    n_blocks   = n_blocks_m * n_blocks_n
    n_zero     = int(sparsity * n_blocks)

    zero_blocks = rng.choice(n_blocks, n_zero, replace=False)
    for b in zero_blocks:
        bi = b // n_blocks_n
        bj = b % n_blocks_n
        r_start, r_end = bi * bm, min((bi + 1) * bm, M)
        c_start, c_end = bj * bn, min((bj + 1) * bn, N)
        values[r_start:r_end, c_start:c_end] = 0.0

    return SparseMatrix(M, N, values=values)


def nm_sparsity(
    M: int,
    N: int,
    n: int = 2,
    m: int = 4,
    seed: Optional[int] = None,
    dtype: np.dtype = np.float32,
) -> SparseMatrix:
    """
    N:M structured sparsity (e.g., 2:4 used in NVIDIA Ampere).
    In every group of M consecutive elements in a row, exactly N are non-zero.
    """
    rng = np.random.default_rng(seed)
    values = rng.standard_normal((M, N)).astype(dtype)
    for row in range(M):
        for start in range(0, N, m):
            end = min(start + m, N)
            group = values[row, start:end]
            k_keep = min(n, end - start)
            top_k = np.argsort(np.abs(group))[::-1][:k_keep]
            mask = np.zeros(end - start, dtype=np.float32)
            mask[top_k] = 1.0
            values[row, start:end] = group * mask
    return SparseMatrix(M, N, values=values)


def apply_sparsity_to_matrix(
    mat: SparseMatrix,
    sparsity: float,
    structured: bool = False,
    seed: Optional[int] = None,
) -> SparseMatrix:
    """
    Apply sparsity to an existing SparseMatrix in-place (returns new object).
    """
    rng = np.random.default_rng(seed)
    M, N = mat.M, mat.N
    if structured:
        return block_sparsity(M, N, sparsity, seed=seed)
    else:
        mask = (rng.random((M, N)) >= sparsity).astype(np.float32)
        new_values = mat.dense * mask
        return SparseMatrix(M, N, sparsity=sparsity, values=new_values)


def slow_sparsification_schedule(
    M: int,
    N: int,
    target_sparsity: float,
    n_steps: int = 10,
    seed: Optional[int] = None,
) -> list[SparseMatrix]:
    """
    Reproduce SIGMA paper's slow sparsification: sparsity increases from 0
    to target_sparsity over n_steps gradient-descent iterations.
    Returns list of SparseMatrix at each step.
    """
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((M, N)).astype(np.float32)
    matrices = []
    for step in range(n_steps + 1):
        s = target_sparsity * (step / n_steps)
        mask = (rng.random((M, N)) >= s).astype(np.float32)
        matrices.append(SparseMatrix(M, N, sparsity=s,
                                     values=base * mask))
    return matrices


def memory_footprint_comparison(
    M: int,
    N: int,
    sparsity: float,
    data_bits: int = 16,
) -> dict:
    """
    Compare memory footprints of different sparse formats.
    Matches Fig. 7 in the paper.
    """
    total = M * N
    nnz   = int(total * (1.0 - sparsity))

    # Dense
    dense_bytes = total * data_bits // 8

    # CSR: nnz values + nnz column indices (log2(N) bits each) + M+1 row pointers
    csr_val   = nnz * data_bits // 8
    csr_colidx = nnz * int(np.ceil(np.log2(max(N, 2)))) // 8
    csr_rowptr = (M + 1) * 4
    csr_bytes  = csr_val + csr_colidx + csr_rowptr

    # Bitmap: nnz values + 1-bit-per-element bitmap
    bm_val   = nnz * data_bits // 8
    bm_meta  = (total + 7) // 8
    bm_bytes = bm_val + bm_meta

    # RLC-4 (4-bit run lengths): nnz values + nnz 4-bit run-length codes
    rlc4_val  = nnz * data_bits // 8
    rlc4_meta = nnz * 4 // 8
    rlc4_bytes = rlc4_val + rlc4_meta

    return {
        "dense_bytes":  dense_bytes,
        "csr_bytes":    csr_bytes,
        "bitmap_bytes": bm_bytes,
        "rlc4_bytes":   rlc4_bytes,
        "nnz":          nnz,
        "sparsity":     sparsity,
    }
