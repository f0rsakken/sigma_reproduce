"""
GEMM mapper: tiles a full GEMM onto SIGMA hardware and builds an execution plan.

Responsibilities:
  1. Tile the (M, K, N) GEMM into chunks that fit in max_dpes * k PEs
  2. For each tile, call SparsityController.compile() to get routing tables
  3. Select the best dataflow per tile via select_best_dataflow()
  4. Return a MappingPlan consumed by the simulator

Tiling strategy:
  - K is not tiled (a full K-slice fits in one pass; SIGMA accumulates along K)
  - N is tiled into chunks of (max_dpes * k) output columns
  - M is not tiled (streaming rows are processed sequentially)

This mirrors the paper's description of Flex-DPU allocation:
  "Each GEMM operation reserves a contiguous group of Flex-DPEs."
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from math import ceil, log2
from typing import List, Optional, Dict, Tuple

from ..core.matrix import BitmapMatrix, SparseMatrix
from ..core.sparsity_ctrl import SparsityController, BitmapCompilationResult
from .dataflow import DataflowType, DataflowConfig, select_best_dataflow


@dataclass
class TilePlan:
    """Execution plan for one (M, K, N_tile) tile."""
    tile_id: int
    m_start: int
    m_end:   int
    k_start: int
    k_end:   int
    n_start: int
    n_end:   int

    dataflow:    DataflowConfig
    compilation: BitmapCompilationResult

    # slice of the dense matrices for functional simulation
    mk_slice: Optional[np.ndarray] = None   # (M_tile, K)
    kn_slice: Optional[np.ndarray] = None   # (K, N_tile)


@dataclass
class MappingPlan:
    """Complete mapping of a GEMM onto SIGMA hardware."""
    M: int
    K: int
    N: int

    dpe_size:  int
    max_dpes:  int
    bandwidth: int
    pipeline_depth: int

    tiles: List[TilePlan] = field(default_factory=list)

    # aggregate metrics (filled by mapper)
    total_cycles:    int   = 0
    total_useful_macs: int = 0

    def overall_efficiency(self) -> float:
        total_pe_cycles = self.total_cycles * self.max_dpes * self.dpe_size
        return (self.total_useful_macs / max(total_pe_cycles, 1))

    def summary(self) -> str:
        lines = [
            f"MappingPlan GEMM({self.M}, {self.K}, {self.N})",
            f"  Hardware    : {self.max_dpes} DPEs x k={self.dpe_size}",
            f"  Tiles       : {len(self.tiles)}",
            f"  Total cycles: {self.total_cycles}",
            f"  Overall eff.: {self.overall_efficiency():.1%}",
        ]
        return "\n".join(lines)


class GEMMMapper:
    """
    Maps a full GEMM (with sparsity) onto SIGMA hardware.

    Parameters
    ----------
    dpe_size  : k — multipliers per Flex-DPE
    max_dpes  : maximum Flex-DPEs available in the engine
    bandwidth : SRAM bandwidth in elements per cycle
    """

    def __init__(self, dpe_size: int = 64, max_dpes: int = 128,
                 bandwidth: int = 128):
        self.k        = dpe_size
        self.max_dpes = max_dpes
        self.bw       = bandwidth
        self.pipeline_depth = 2 + ceil(log2(max(dpe_size, 2)))
        self.ctrl = SparsityController(dpe_size, max_dpes, bandwidth)

    # ─────────────────────────────────────────── main entry
    def map(
        self,
        mk_mat: SparseMatrix,
        kn_mat: SparseMatrix,
    ) -> MappingPlan:
        """
        Build a complete mapping plan for GEMM: MK @ KN = MN.

        Parameters
        ----------
        mk_mat : M x K  (streaming / activation matrix)
        kn_mat : K x N  (stationary / weight matrix)
        """
        M, K = mk_mat.M, mk_mat.N
        K2, N = kn_mat.M, kn_mat.N
        assert K == K2, f"K mismatch: {K} vs {K2}"

        plan = MappingPlan(
            M=M, K=K, N=N,
            dpe_size=self.k,
            max_dpes=self.max_dpes,
            bandwidth=self.bw,
            pipeline_depth=self.pipeline_depth,
        )

        mk_bm = mk_mat.to_bitmap()
        kn_bm = kn_mat.to_bitmap()

        # tile N dimension into chunks of (max_dpes * k) output cols
        n_tile = self.max_dpes * self.k
        tile_id = 0

        for n_start in range(0, N, n_tile):
            n_end = min(n_start + n_tile, N)

            # slice the KN bitmap for this N-tile
            kn_tile_data   = kn_mat.dense[:, n_start:n_end]
            kn_tile_bitmap = kn_bm.bitmap[:, n_start:n_end]
            kn_tile_bm = BitmapMatrix(
                data=kn_tile_data.astype(np.float32),
                bitmap=kn_tile_bitmap.astype(np.int8),
                shape=(K, n_end - n_start),
            )

            # compile bitmap for this tile
            compilation = self.ctrl.compile(mk_bm, kn_tile_bm)

            # select best dataflow
            df_cfg = select_best_dataflow(
                M=M, K=K, N=n_end - n_start,
                nnz_mk=int(mk_bm.nnz),
                nnz_kn=int(kn_tile_bm.nnz),
                dpe_size=self.k,
                max_dpes=self.max_dpes,
                bandwidth=self.bw,
                pipeline_depth=self.pipeline_depth,
            )

            tile = TilePlan(
                tile_id=tile_id,
                m_start=0,        m_end=M,
                k_start=0,        k_end=K,
                n_start=n_start,  n_end=n_end,
                dataflow=df_cfg,
                compilation=compilation,
                mk_slice=mk_mat.dense,
                kn_slice=kn_mat.dense[:, n_start:n_end],
            )
            plan.tiles.append(tile)
            plan.total_cycles     += df_cfg.total_latency
            plan.total_useful_macs += (compilation.total_nstat
                                       * compilation.total_nstream // max(K, 1))
            tile_id += 1

        return plan

    # ─────────────────────────────────────────── utility
    def tpu_baseline_cycles(
        self,
        M: int, K: int, N: int,
        sparsity_mk: float = 0.0,
        sparsity_kn: float = 0.0,
        tpu_size: int = 128,
    ) -> int:
        """
        Estimate cycles for a TPU-like systolic array (128×128) on the same GEMM.
        TPU maps the larger side of (M, N) stationary; suffers from:
          - rigid shape → under-utilization when dimensions don't match array
          - sparsity not exploited → zeros waste compute
        """
        # Utilization limited by how well M, N fit the tpu_size
        # If MK is stationary: util = min(M, tpu_size) / tpu_size
        stat_util_m = min(M, tpu_size) / tpu_size
        stat_util_n = min(N, tpu_size) / tpu_size
        tpu_util = stat_util_m * stat_util_n

        # base dense cycles (systolic array)
        base_cycles = ceil(M / tpu_size) * ceil(N / tpu_size) * (K + tpu_size - 1)

        # sparsity hurts TPU: zeros are still processed
        # activation sparsity: zeros stream through, multiplied, wasted
        # effective throughput reduced by density product
        density = (1.0 - sparsity_mk) * (1.0 - sparsity_kn)
        # useful work fraction (TPU still runs same cycles even with zeros)
        return base_cycles

    def __repr__(self) -> str:
        return (f"GEMMMapper(k={self.k}, max_dpes={self.max_dpes}, "
                f"bw={self.bw}, pipeline_depth={self.pipeline_depth})")
