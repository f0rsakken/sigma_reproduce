"""
Performance metrics collected by the SIGMA simulator.

Definitions match paper Table II exactly:

  Loading Latency   : cycles to load stationary matrix into PE buffers.
                      NOT overlapped with compute.
  Streaming Latency : cycles to stream non-stationary matrix.
                      OVERLAPS with partial-sum generation and accumulation.
  Add Latency       : pipeline drain after last streaming element.
                      NOT overlapped with compute.
  Total Latency     : Loading + Streaming + Add + Writeback.

  Stat. Utilization : Useful non-zero stationary elements /
                      (allocated_DPEs * k).
  Compute Efficiency: Useful MACs /
                      (Streaming_Latency * allocated_DPEs * k).
  Overall Efficiency: Useful MACs /
                      (Total_Latency * allocated_DPEs * k).
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class CycleTrace:
    """Per-cycle activity log for one streaming pass."""
    cycle: int
    phase: str              # "loading" | "streaming" | "add" | "writeback"
    active_pes: int         # PEs doing useful work this cycle
    total_pes:  int
    macs_this_cycle: int


@dataclass
class SimMetrics:
    """Aggregate simulation metrics for one GEMM execution."""

    # hardware config
    dpe_size:  int
    n_dpes:    int
    bandwidth: int

    # dimensions
    M: int
    K: int
    N: int
    sparsity_mk: float
    sparsity_kn: float

    # cycle breakdown
    loading_latency:   int = 0
    streaming_latency: int = 0
    add_latency:       int = 0
    writeback_latency: int = 1
    total_latency:     int = 0

    # utilization / efficiency
    stat_utilization:   float = 0.0
    compute_efficiency: float = 0.0
    overall_efficiency: float = 0.0

    # correctness
    max_output_error: float = 0.0   # vs reference dense result
    output_correct:   bool  = True

    # raw counts
    useful_macs:  int = 0
    wasted_macs:  int = 0

    # per-tile breakdown
    tile_metrics: List[Dict] = field(default_factory=list)

    # optional cycle trace
    cycle_trace: List[CycleTrace] = field(default_factory=list)

    # ── derived
    def effective_tflops(self, clock_ghz: float = 0.5) -> float:
        """Effective TFLOPS = 2 * useful_macs / (total_latency * clock_period)."""
        if self.total_latency == 0:
            return 0.0
        clock_period_s = 1.0 / (clock_ghz * 1e9)
        total_s = self.total_latency * clock_period_s
        return 2.0 * self.useful_macs / total_s / 1e12

    def speedup_over(self, other: "SimMetrics") -> float:
        if other.total_latency == 0:
            return float("inf")
        return other.total_latency / max(self.total_latency, 1)

    def to_dict(self) -> Dict:
        return {
            "M": self.M, "K": self.K, "N": self.N,
            "sparsity_mk": self.sparsity_mk,
            "sparsity_kn": self.sparsity_kn,
            "dpe_size": self.dpe_size,
            "n_dpes": self.n_dpes,
            "loading_latency": self.loading_latency,
            "streaming_latency": self.streaming_latency,
            "add_latency": self.add_latency,
            "total_latency": self.total_latency,
            "stat_utilization": self.stat_utilization,
            "compute_efficiency": self.compute_efficiency,
            "overall_efficiency": self.overall_efficiency,
            "useful_macs": self.useful_macs,
            "output_correct": self.output_correct,
            "max_output_error": self.max_output_error,
        }

    def summary(self) -> str:
        lines = [
            f"── SIGMA SimMetrics ────────────────────",
            f"GEMM            : ({self.M}, {self.K}, {self.N})",
            f"Sparsity MK/KN  : {self.sparsity_mk:.0%} / {self.sparsity_kn:.0%}",
            f"Hardware        : {self.n_dpes} DPEs x k={self.dpe_size}",
            f"─ Cycle breakdown ──────────────────────",
            f"Loading latency : {self.loading_latency:>8} cycles",
            f"Streaming lat.  : {self.streaming_latency:>8} cycles",
            f"Add latency     : {self.add_latency:>8} cycles",
            f"Total latency   : {self.total_latency:>8} cycles",
            f"─ Efficiency ───────────────────────────",
            f"Stat utilization: {self.stat_utilization:>7.1%}",
            f"Compute eff.    : {self.compute_efficiency:>7.1%}",
            f"Overall eff.    : {self.overall_efficiency:>7.1%}",
            f"Useful MACs     : {self.useful_macs:>8,}",
            f"─ Correctness ──────────────────────────",
            f"Output correct  : {self.output_correct}",
            f"Max error       : {self.max_output_error:.2e}",
            f"────────────────────────────────────────",
        ]
        return "\n".join(lines)
