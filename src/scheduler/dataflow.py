"""
Dataflow selection for SIGMA (paper Sec. IV-D).

SIGMA supports three dataflows; the controller picks the most efficient one:

  KN_STATIONARY  (N-sta, M-str)  — weight-stationary
      KN matrix held stationary in PEs; MK rows stream in.
      Streaming rows reused spatially across stationary columns.

  MK_STATIONARY  (M-sta, N-str)  — input-stationary
      MK matrix held stationary; KN columns stream in.
      Symmetric to the above.

  NO_LOCAL_REUSE (MN-str, KN-str) — no reuse
      Both matrices stream; guarantees 100% PE utilization
      but requires maximum interconnect bandwidth.

Cycle formulas (derived from paper Table II + pipeline model):

  pipeline_depth = 2 + ceil(log2(k))

  For KN_STATIONARY:
    n_stat   = nnz(KN) after masking with streaming bitmap
    n_stream = nnz(MK) effective rows
    n_folds  = ceil(n_stat / (max_dpes * k))
    Loading  = ceil(n_stat / bw)
    Streaming= n_folds * effective_stream_rows
    Add      = pipeline_depth - 1
    Writeback= 1
    Total    = Loading + Streaming + Add + Writeback

  Utilization and efficiency metrics follow paper Table II.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from enum import Enum, auto
from math import ceil, log2
from typing import Dict, Tuple


class DataflowType(Enum):
    KN_STATIONARY  = auto()   # KN stationary, MK streaming  (weight-stationary)
    MK_STATIONARY  = auto()   # MK stationary, KN streaming  (input-stationary)
    NO_LOCAL_REUSE = auto()   # both matrices stream


@dataclass
class DataflowConfig:
    dataflow: DataflowType

    # dimensions
    M: int
    K: int
    N: int

    # sparsity
    nnz_stat:   int   # non-zeros in stationary matrix (after REGOR masking)
    nnz_stream: int   # non-zeros in streaming matrix

    # hardware params
    dpe_size:   int   # k
    max_dpes:   int
    bandwidth:  int   # elements per cycle
    pipeline_depth: int  # 2 + ceil(log2(k))

    # ── cycle breakdown (computed on init)
    loading_latency:   int = 0
    streaming_latency: int = 0
    add_latency:       int = 0
    writeback_latency: int = 1
    total_latency:     int = 0

    # ── efficiency metrics
    stat_utilization:  float = 0.0   # Nstat / (n_dpes * k)
    compute_efficiency:float = 0.0   # useful MACs / (streaming_lat * n_dpes * k)
    overall_efficiency:float = 0.0   # useful MACs / (total * n_dpes * k)

    def __post_init__(self) -> None:
        self._compute()

    def _compute(self) -> None:
        k   = self.dpe_size
        bw  = self.bandwidth
        pd  = self.pipeline_depth
        M, K, N = self.M, self.K, self.N

        n_dpes = min(ceil(self.nnz_stat / max(k, 1)), self.max_dpes)
        n_dpes = max(n_dpes, 1)
        n_folds = ceil(self.nnz_stat / max(n_dpes * k, 1))

        if self.dataflow == DataflowType.NO_LOCAL_REUSE:
            # stream everything; no stationary loading phase
            total_pairs = self.nnz_stat * self.nnz_stream  # simplified
            self.loading_latency   = 0
            self.streaming_latency = ceil(M * K / max(bw, 1)) * ceil(N / max(bw, 1))
            self.add_latency       = pd - 1
        else:
            self.loading_latency   = ceil(self.nnz_stat / max(bw, 1))
            # effective streaming rows: rows of streaming matrix that have at least
            # one non-zero in the K positions covered by the current stationary slice
            eff_stream_rows = ceil(self.nnz_stream / max(K, 1))
            self.streaming_latency = n_folds * max(eff_stream_rows, 1)
            self.add_latency       = pd - 1

        self.writeback_latency = 1
        self.total_latency = (self.loading_latency + self.streaming_latency
                              + self.add_latency + self.writeback_latency)

        # useful MACs = nnz_stat * nnz_stream / K  (each streaming elem paired
        # with one full stationary column/row of length K)
        useful_macs = self.nnz_stat * self.nnz_stream / max(K, 1)

        total_pe_cycles = self.total_latency * n_dpes * k
        stream_pe_cycles = self.streaming_latency * n_dpes * k

        # stat_utilization = fraction of allocated PE slots used per fold
        # = nnz_stat / (n_dpes * k * n_folds), clamped to [0, 1]
        self.stat_utilization   = min(
            self.nnz_stat / max(n_dpes * k * n_folds, 1), 1.0
        )
        self.compute_efficiency = (useful_macs / max(stream_pe_cycles, 1)
                                   if stream_pe_cycles > 0 else 0.0)
        self.overall_efficiency = (useful_macs / max(total_pe_cycles, 1)
                                   if total_pe_cycles > 0 else 0.0)

    # ── pretty
    def summary(self) -> str:
        lines = [
            f"Dataflow        : {self.dataflow.name}",
            f"GEMM            : ({self.M}, {self.K}, {self.N})",
            f"Nnz stat/stream : {self.nnz_stat} / {self.nnz_stream}",
            f"Loading latency : {self.loading_latency} cycles",
            f"Streaming latency:{self.streaming_latency} cycles",
            f"Add latency     : {self.add_latency} cycles",
            f"Total latency   : {self.total_latency} cycles",
            f"Stat utilization: {self.stat_utilization:.1%}",
            f"Compute eff.    : {self.compute_efficiency:.1%}",
            f"Overall eff.    : {self.overall_efficiency:.1%}",
        ]
        return "\n".join(lines)


def select_best_dataflow(
    M: int, K: int, N: int,
    nnz_mk: int,     # non-zeros in MK
    nnz_kn: int,     # non-zeros in KN
    dpe_size: int,
    max_dpes: int,
    bandwidth: int,
    pipeline_depth: int,
) -> DataflowConfig:
    """
    Evaluate KN_STATIONARY and MK_STATIONARY and return the one with
    higher overall_efficiency (matching paper Sec. IV-D selection rule).
    """
    configs = [
        DataflowConfig(
            dataflow=DataflowType.KN_STATIONARY,
            M=M, K=K, N=N,
            nnz_stat=nnz_kn,
            nnz_stream=nnz_mk,
            dpe_size=dpe_size,
            max_dpes=max_dpes,
            bandwidth=bandwidth,
            pipeline_depth=pipeline_depth,
        ),
        DataflowConfig(
            dataflow=DataflowType.MK_STATIONARY,
            M=M, K=K, N=N,
            nnz_stat=nnz_mk,
            nnz_stream=nnz_kn,
            dpe_size=dpe_size,
            max_dpes=max_dpes,
            bandwidth=bandwidth,
            pipeline_depth=pipeline_depth,
        ),
    ]
    return max(configs, key=lambda c: c.overall_efficiency)
