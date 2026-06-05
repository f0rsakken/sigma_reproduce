"""
Sparse matrix representation with SIGMA's bitmap compression format.

SIGMA uses a bitmap where each element has a 1-bit indicator for non-zero,
plus compact storage of only the non-zero values.  This gives constant
metadata overhead regardless of sparsity level (unlike CSR/CSC whose
metadata grows with NNZ).
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict


@dataclass
class BitmapMatrix:
    """
    Sparse matrix in SIGMA's bitmap format.

    bitmap : binary mask (M x N), 1 = non-zero position
    data   : full dense array (M x N); zeros exist but are never transferred
    """
    data: np.ndarray
    bitmap: np.ndarray
    shape: Tuple[int, int]

    # ------------------------------------------------------------------ factory
    @classmethod
    def from_dense(cls, dense: np.ndarray) -> "BitmapMatrix":
        bitmap = (dense != 0).astype(np.int8)
        return cls(data=dense.astype(np.float32), bitmap=bitmap, shape=dense.shape)

    @classmethod
    def from_mask(cls, dense: np.ndarray, mask: np.ndarray) -> "BitmapMatrix":
        assert dense.shape == mask.shape
        masked = dense * mask
        return cls(data=masked.astype(np.float32),
                   bitmap=mask.astype(np.int8),
                   shape=dense.shape)

    # ------------------------------------------------------------------ props
    @property
    def nnz(self) -> int:
        return int(self.bitmap.sum())

    @property
    def sparsity(self) -> float:
        total = self.shape[0] * self.shape[1]
        return 1.0 - self.nnz / total if total > 0 else 0.0

    def nonzero_values(self) -> np.ndarray:
        return self.data[self.bitmap == 1]

    def nonzero_indices(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.where(self.bitmap == 1)

    def row_nnz(self) -> np.ndarray:
        return self.bitmap.sum(axis=1)

    def col_nnz(self) -> np.ndarray:
        return self.bitmap.sum(axis=0)

    # ------------------------------------------------------------------ memory
    def memory_bytes(self, data_bits: int = 32) -> Dict[str, int]:
        """Breakdown of SIGMA bitmap format memory footprint."""
        total_elems = self.shape[0] * self.shape[1]
        meta_bytes = (total_elems + 7) // 8        # 1 bit per element
        data_bytes = self.nnz * data_bits // 8
        return {"data_bytes": data_bytes, "meta_bytes": meta_bytes,
                "total_bytes": data_bytes + meta_bytes}

    def __repr__(self) -> str:
        m, n = self.shape
        return (f"BitmapMatrix({m}x{n}, nnz={self.nnz}, "
                f"sparsity={self.sparsity:.1%})")


class SparseMatrix:
    """
    High-level sparse matrix that can generate BitmapMatrix and provide
    a reference dense result for correctness checking.
    """

    def __init__(self,
                 M: int,
                 N: int,
                 sparsity: float = 0.0,
                 values: Optional[np.ndarray] = None,
                 seed: Optional[int] = None):
        self.M = M
        self.N = N
        self._sparsity = sparsity

        rng = np.random.default_rng(seed)
        if values is not None:
            self._dense = values.astype(np.float32)
        else:
            self._dense = rng.standard_normal((M, N)).astype(np.float32)

        # apply sparsity mask
        if sparsity > 0.0:
            mask = (rng.random((M, N)) >= sparsity).astype(np.float32)
            self._dense = self._dense * mask

        self._bitmap: Optional[BitmapMatrix] = None

    # ------------------------------------------------------------------ props
    @property
    def shape(self) -> Tuple[int, int]:
        return (self.M, self.N)

    @property
    def sparsity(self) -> float:
        return self.to_bitmap().sparsity

    @property
    def dense(self) -> np.ndarray:
        return self._dense

    # ------------------------------------------------------------------ factory helpers
    @classmethod
    def from_dense(cls, arr: np.ndarray) -> "SparseMatrix":
        m, n = arr.shape
        obj = cls(m, n, values=arr)
        return obj

    # ------------------------------------------------------------------ conversion
    def to_bitmap(self) -> BitmapMatrix:
        if self._bitmap is None:
            self._bitmap = BitmapMatrix.from_dense(self._dense)
        return self._bitmap

    # ------------------------------------------------------------------ math
    def matmul_reference(self, other: "SparseMatrix") -> np.ndarray:
        """Dense reference result for output verification."""
        assert self.N == other.M, "Incompatible dimensions for matmul"
        return self._dense @ other._dense

    def __repr__(self) -> str:
        bm = self.to_bitmap()
        return (f"SparseMatrix({self.M}x{self.N}, "
                f"sparsity={bm.sparsity:.1%}, nnz={bm.nnz})")
