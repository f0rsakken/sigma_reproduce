"""
Sparsity Controller — global controller that compiles bitmap metadata into
SIGMA's mapping/scheduling plan (paper Sec. IV-C and walkthrough in Sec. IV-E).

7-step pipeline (Fig. 5 in paper):
  i)   Load MK bitmap and KN bitmap from memory
  ii)  Row-wise OR of streaming bitmap → REGOR registers;
       Element-wise AND(REGOR, stationary column) → stationary' bitmap
  iii) Count ones in stationary' → Nstat → num Flex-DPEs = ceil(Nstat / k)
  iv)  Unicast stationary values to PE buffers via Benes (loading phase)
  v)   Scan streaming bitmap row → assign counter per non-zero → SRC-DEST table
  vi)  Compute Benes routing bits: abs(src_id − dest_id) (naïve routing)
  vii) Multicast streaming values to Flex-DPEs via routing bits

For each GEMM the controller operates on ONE (stationary, streaming) pair
and produces a BitmapCompilationResult consumed by the simulator.
"""

import numpy as np
from math import ceil
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from .matrix import BitmapMatrix


# ─────────────────────────────────────────────────────────────────────────────
# Data structures returned by the compiler
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class StatLoadEntry:
    """One row of the stationary loading plan."""
    output_col: int              # which output column this entry contributes to
    k_index: int                 # K-dimension index (row in KN or col in MK)
    value: float                 # non-zero value
    pe_slot: int                 # which PE slot inside its Flex-DPE


@dataclass
class SrcDestEntry:
    """One row of the SRC-DEST routing table for a streaming element."""
    stream_row: int              # m-index of the streaming row
    k_index: int                 # K-dimension index of the non-zero
    value: float                 # streaming non-zero value
    dest_pe_slots: List[int]     # PE slots (within assigned Flex-DPEs) to receive it
    routing_bits: List[int]      # abs(src_id - dest_id) for Benes routing


@dataclass
class BitmapCompilationResult:
    """Full compilation output for one GEMM operation."""
    # dimensions
    M: int
    K: int
    N: int

    # step ii: stationary' bitmap (K x N after masking with REGOR)
    stationary_prime: np.ndarray         # K x N, int8

    # step iii
    nstat_per_col: np.ndarray            # (N,) — non-zeros per KN column
    n_flex_dpes_per_col: np.ndarray      # (N,) — DPEs allocated per output col

    # step iv: loading plan
    stat_load_plan: List[StatLoadEntry]

    # steps v-vi: routing tables
    src_dest_table: List[SrcDestEntry]

    # raw bitmaps
    streaming_bitmap: np.ndarray         # M x K (MK bitmap for streaming)
    stationary_bitmap: np.ndarray        # K x N (KN bitmap for stationary)

    # global stats
    total_nstat: int = 0
    total_nstream: int = 0
    max_dpes_needed: int = 0


# ─────────────────────────────────────────────────────────────────────────────
# Controller
# ─────────────────────────────────────────────────────────────────────────────

class SparsityController:
    """
    SIGMA global sparsity controller.

    Parameters
    ----------
    dpe_size   : k — multipliers per Flex-DPE
    max_dpes   : maximum Flex-DPEs available in the engine
    bandwidth  : SRAM read bandwidth (elements per cycle)
    """

    def __init__(self, dpe_size: int, max_dpes: int, bandwidth: int):
        self.k         = dpe_size
        self.max_dpes  = max_dpes
        self.bandwidth = bandwidth

    # ─────────────────────────────────────────── public API
    def compile(
        self,
        mk_mat: BitmapMatrix,   # M x K  streaming matrix (MK)
        kn_mat: BitmapMatrix,   # K x N  stationary matrix (KN)
        fast: bool = False,
    ) -> BitmapCompilationResult:
        """
        Run the 7-step bitmap compilation pipeline.

        Assumes KN-stationary, MK-streaming dataflow.
        For MK-stationary call compile(kn_mat.T, mk_mat.T) and transpose result.

        fast=True: skip routing table construction (steps iv-vi); uses analytical
        NNZ counts only. Suitable for large matrices where cycle counts are what
        matter, not the per-element routing plan.
        """
        M, K1 = mk_mat.shape
        K2, N = kn_mat.shape
        assert K1 == K2, f"K mismatch: MK has K={K1}, KN has K={K2}"
        K = K1

        # Auto-enable fast mode for matrices with > 2M total elements
        if not fast and (M * K + K * N) > 2_000_000:
            fast = True

        # ── Step i: load bitmaps
        mk_bmp = mk_mat.bitmap.astype(np.int8)   # M x K
        kn_bmp = kn_mat.bitmap.astype(np.int8)   # K x N

        # ── Step ii: REGOR = row-wise OR of streaming bitmap
        # REGOR[k] = 1 if any row of MK has a non-zero at column k
        regor = mk_bmp.any(axis=0).astype(np.int8)  # shape (K,)

        # stationary'[k, n] = regor[k] AND kn_bmp[k, n]
        # only non-zeros that are "useful" (paired with at least one streaming value)
        stat_prime = (kn_bmp * regor[:, np.newaxis]).astype(np.int8)   # K x N

        # ── Step iii: count Nstat per output column
        nstat_per_col = stat_prime.sum(axis=0)                  # (N,)
        n_dpes_per_col = np.ceil(nstat_per_col / self.k).astype(int)
        n_dpes_per_col = np.minimum(n_dpes_per_col, self.max_dpes)
        max_dpes_needed = int(n_dpes_per_col.max()) if len(n_dpes_per_col) > 0 else 1

        # ── Step iv: build stationary loading plan (vectorized)
        # ── Fast path: skip detailed routing table for large matrices
        if fast:
            total_nstat   = int(stat_prime.sum())
            total_nstream = int(mk_bmp.sum())
            return BitmapCompilationResult(
                M=M, K=K, N=N,
                stationary_prime=stat_prime,
                nstat_per_col=nstat_per_col,
                n_flex_dpes_per_col=n_dpes_per_col,
                stat_load_plan=[],
                src_dest_table=[],
                streaming_bitmap=mk_bmp,
                stationary_bitmap=kn_bmp,
                total_nstat=total_nstat,
                total_nstream=total_nstream,
                max_dpes_needed=max_dpes_needed,
            )

        stat_k_idx, stat_n_idx = np.where(stat_prime == 1)   # all non-zeros in stat'
        # pe_slot for each non-zero: its rank within its column, mod k
        col_rank = np.zeros(len(stat_k_idx), dtype=np.int32)
        for n_col in np.unique(stat_n_idx):
            col_mask = stat_n_idx == n_col
            col_rank[col_mask] = np.arange(col_mask.sum(), dtype=np.int32) % self.k

        stat_load_plan: List[StatLoadEntry] = [
            StatLoadEntry(
                output_col=int(n),
                k_index=int(k_i),
                value=float(kn_mat.data[k_i, n]),
                pe_slot=int(slot),
            )
            for k_i, n, slot in zip(stat_k_idx, stat_n_idx, col_rank)
        ]

        # ── Step v & vi: SRC-DEST table + routing bits (vectorized)
        # For large matrices, build a k_idx → (n_idx, pe_slot) lookup table
        # then process each streaming non-zero in one vectorized pass.
        k_to_dests: Dict[int, List[Tuple[int, int]]] = {}
        for k_i, n, slot in zip(stat_k_idx, stat_n_idx, col_rank):
            k_i_int = int(k_i)
            if k_i_int not in k_to_dests:
                k_to_dests[k_i_int] = []
            k_to_dests[k_i_int].append((int(n), int(slot)))

        src_dest_table: List[SrcDestEntry] = []
        stream_rows, stream_k_idx = np.where(mk_bmp == 1)
        for m, k_idx in zip(stream_rows, stream_k_idx):
            dests = k_to_dests.get(int(k_idx), [])
            if not dests:
                continue
            dest_pe_slots    = [slot for _, slot in dests]
            routing_bits_list = [abs(int(k_idx) - slot) for _, slot in dests]
            src_dest_table.append(SrcDestEntry(
                stream_row=int(m),
                k_index=int(k_idx),
                value=float(mk_mat.data[m, k_idx]),
                dest_pe_slots=dest_pe_slots,
                routing_bits=routing_bits_list,
            ))

        total_nstat   = int(stat_prime.sum())
        total_nstream = int(mk_bmp.sum())

        return BitmapCompilationResult(
            M=M, K=K, N=N,
            stationary_prime=stat_prime,
            nstat_per_col=nstat_per_col,
            n_flex_dpes_per_col=n_dpes_per_col,
            stat_load_plan=stat_load_plan,
            src_dest_table=src_dest_table,
            streaming_bitmap=mk_bmp,
            stationary_bitmap=kn_bmp,
            total_nstat=total_nstat,
            total_nstream=total_nstream,
            max_dpes_needed=max_dpes_needed,
        )

    # ─────────────────────────────────────────── helper: cycle estimates
    def estimate_cycles(
        self,
        result: BitmapCompilationResult,
        pipeline_depth: int,
    ) -> Dict[str, int]:
        """
        Estimate cycle breakdown from a compiled result.

        pipeline_depth : Flex-DPE pipeline depth = 2 + ceil(log2(k))
        """
        bw = self.bandwidth

        # effective streaming rows: rows that have at least one non-zero
        # after masking with the stationary column being processed
        # simplified: count unique stream rows in src_dest_table
        stream_rows_seen = set(e.stream_row for e in result.src_dest_table)
        n_stream_rows = len(stream_rows_seen)

        loading  = ceil(result.total_nstat / max(bw, 1))
        streaming = n_stream_rows
        add      = pipeline_depth - 1
        writeback = 1
        total    = loading + streaming + add + writeback

        return {
            "loading_latency":   loading,
            "streaming_latency": streaming,
            "add_latency":       add,
            "writeback_latency": writeback,
            "total_latency":     total,
        }

    # ─────────────────────────────────────────── debug
    def print_summary(self, result: BitmapCompilationResult) -> None:
        print(f"GEMM ({result.M} x {result.K} x {result.N})")
        print(f"  total Nstat  : {result.total_nstat}")
        print(f"  total Nstream: {result.total_nstream}")
        print(f"  max DPEs     : {result.max_dpes_needed}")
        print(f"  load entries : {len(result.stat_load_plan)}")
        print(f"  src-dest rows: {len(result.src_dest_table)}")
