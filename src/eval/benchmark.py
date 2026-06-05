"""
Benchmarking and evaluation suite — reproduces results from SIGMA paper Sec. VI.

Key comparisons:
  1. SIGMA vs TPU (dense regular, dense irregular, sparse irregular)
  2. Efficiency at varying sparsity levels (0%, 30%, 50%, 70%, 80%, 90%)
  3. Dataflow comparison (N-sta/M-str vs M-sta/N-str vs no-reuse)
  4. Flex-DPE size design-space exploration

Usage:
  runner = BenchmarkRunner()
  results = runner.run_all()
  runner.print_report(results)

  # Custom workload profiling
  runner.profile_custom(M=1024, K=512, N=1024,
                        sparsity_mk=0.8, sparsity_kn=0.5)
"""

from __future__ import annotations

import time
import numpy as np
from dataclasses import dataclass, field
from math import ceil
from typing import Dict, List, Optional, Tuple

from ..simulator.sigma_sim import SIGMASim
from ..simulator.metrics import SimMetrics
from ..workloads.gemm_shapes import (
    WORKLOADS, WorkloadSpec, GEMMShape, custom_workload
)
from ..workloads.sparsity_gen import random_unstructured_sparsity
from ..core.matrix import SparseMatrix
from ..scheduler.dataflow import DataflowType, DataflowConfig, select_best_dataflow
from math import log2


# ─────────────────────────────────────────────────────────────────────────────
# Result containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BenchmarkResult:
    workload_name: str
    shape: GEMMShape
    sparsity_mk: float
    sparsity_kn: float
    sigma_metrics: SimMetrics
    tpu_metrics:   SimMetrics

    def speedup(self) -> float:
        return self.sigma_metrics.speedup_over(self.tpu_metrics)

    def efficiency_gain(self) -> float:
        return self.sigma_metrics.overall_efficiency - self.tpu_metrics.overall_efficiency

    def to_dict(self) -> Dict:
        return {
            "workload": self.workload_name,
            "M": self.shape.M, "K": self.shape.K, "N": self.shape.N,
            "sparsity_mk": self.sparsity_mk,
            "sparsity_kn": self.sparsity_kn,
            "sigma_total_cycles": self.sigma_metrics.total_latency,
            "tpu_total_cycles": self.tpu_metrics.total_latency,
            "speedup": self.speedup(),
            "sigma_overall_eff": self.sigma_metrics.overall_efficiency,
            "tpu_overall_eff": self.tpu_metrics.overall_efficiency,
            "sigma_stat_util": self.sigma_metrics.stat_utilization,
        }


@dataclass
class SparsitySweepResult:
    workload_name: str
    shape: GEMMShape
    sparsity_levels: List[float]
    sigma_efficiencies: List[float]
    tpu_efficiencies:   List[float]
    speedups: List[float]


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark runner
# ─────────────────────────────────────────────────────────────────────────────

class BenchmarkRunner:
    """
    Runs all SIGMA paper benchmarks and produces a comparison report.

    Parameters
    ----------
    dpe_size  : k per Flex-DPE  (paper: 64 or 128)
    max_dpes  : total Flex-DPEs (paper: 128)
    bandwidth : SRAM bandwidth  (paper: 128 elements/cycle)
    tpu_size  : systolic array side length (paper: 128)
    seed      : random seed for reproducibility
    """

    def __init__(
        self,
        dpe_size:  int = 64,
        max_dpes:  int = 128,
        bandwidth: int = 128,
        tpu_size:  int = 128,
        seed:      int = 42,
    ):
        self.sigma = SIGMASim(dpe_size=dpe_size,
                              max_dpes=max_dpes,
                              bandwidth=bandwidth)
        self.tpu_size  = tpu_size
        self.seed      = seed
        self.dpe_size  = dpe_size
        self.max_dpes  = max_dpes
        self.bandwidth = bandwidth

    # ─────────────────────────────────────────── single GEMM
    def run_single(
        self,
        shape: GEMMShape,
        sparsity_mk: float,
        sparsity_kn: float,
        workload_name: str = "custom",
        max_matrix_elements: int = 20_000_000,
    ) -> BenchmarkResult:
        """
        Run one GEMM and return SIGMA vs TPU comparison.

        max_matrix_elements: skip dense matrix allocation for shapes that
        exceed this size (use analytical model only).
        """
        from ..core.matrix import SparseMatrix
        from math import ceil

        mk_size = shape.M * shape.K
        kn_size = shape.K * shape.N

        if mk_size > max_matrix_elements or kn_size > max_matrix_elements:
            # Analytical fast path: no matrix allocation, just cycle counting
            sigma_m = self.sigma.run_custom(
                shape.M, shape.K, shape.N,
                sparsity_mk, sparsity_kn,
                seed=self.seed, verify=False,
            )
        else:
            mk = random_unstructured_sparsity(shape.M, shape.K, sparsity_mk,
                                              seed=self.seed)
            kn = random_unstructured_sparsity(shape.K, shape.N, sparsity_kn,
                                              seed=self.seed + 1)
            sigma_m = self.sigma.run(mk, kn, verify=True)
        tpu_m   = self.sigma.tpu_baseline(
            shape.M, shape.K, shape.N,
            sparsity_mk, sparsity_kn,
            tpu_size=self.tpu_size,
        )
        return BenchmarkResult(
            workload_name=workload_name,
            shape=shape,
            sparsity_mk=sparsity_mk,
            sparsity_kn=sparsity_kn,
            sigma_metrics=sigma_m,
            tpu_metrics=tpu_m,
        )

    # ─────────────────────────────────────────── standard workloads
    def run_all(
        self,
        sparsity_override: Optional[Tuple[float, float]] = None,
        workload_names: Optional[List[str]] = None,
    ) -> List[BenchmarkResult]:
        """
        Run paper workloads.  workload_names filters to a subset by name.
        Uses each workload's reported sparsity unless sparsity_override is given.
        """
        selected = WORKLOADS
        if workload_names:
            selected = [w for w in WORKLOADS if w.name in workload_names]
        results = []
        for wl in selected:
            sp_mk = sparsity_override[0] if sparsity_override else wl.activation_sparsity
            sp_kn = sparsity_override[1] if sparsity_override else wl.weight_sparsity
            for shape in wl.gemm_shapes:
                r = self.run_single(shape, sp_mk, sp_kn,
                                    workload_name=wl.name)
                results.append(r)
        return results

    # ─────────────────────────────────────────── sparsity sweep
    def sparsity_sweep(
        self,
        shape: GEMMShape,
        sparsity_levels: Optional[List[float]] = None,
        workload_name: str = "sweep",
    ) -> SparsitySweepResult:
        """
        Evaluate SIGMA at multiple sparsity levels.
        Reproduces Fig. 12b / Fig. 13 style analysis.
        """
        if sparsity_levels is None:
            sparsity_levels = [0.0, 0.30, 0.50, 0.70, 0.80, 0.90]

        sigma_effs, tpu_effs, speedups = [], [], []
        for sp in sparsity_levels:
            r = self.run_single(shape, sp, sp, workload_name)
            sigma_effs.append(r.sigma_metrics.overall_efficiency)
            tpu_effs.append(r.tpu_metrics.overall_efficiency)
            speedups.append(r.speedup())

        return SparsitySweepResult(
            workload_name=workload_name,
            shape=shape,
            sparsity_levels=sparsity_levels,
            sigma_efficiencies=sigma_effs,
            tpu_efficiencies=tpu_effs,
            speedups=speedups,
        )

    # ─────────────────────────────────────────── dataflow comparison
    def dataflow_comparison(
        self,
        shape: GEMMShape,
        sparsity_mk: float,
        sparsity_kn: float,
    ) -> Dict[str, DataflowConfig]:
        """
        Compare all three SIGMA dataflows on the same GEMM.
        Reproduces Fig. 10 analysis.
        """
        from math import log2
        pd = 2 + ceil(log2(max(self.dpe_size, 2)))
        mk = random_unstructured_sparsity(shape.M, shape.K, sparsity_mk, seed=self.seed)
        kn = random_unstructured_sparsity(shape.K, shape.N, sparsity_kn, seed=self.seed + 1)

        nnz_mk = mk.to_bitmap().nnz
        nnz_kn = kn.to_bitmap().nnz

        configs = {}
        for df in DataflowType:
            if df == DataflowType.KN_STATIONARY:
                cfg = DataflowConfig(
                    dataflow=df, M=shape.M, K=shape.K, N=shape.N,
                    nnz_stat=nnz_kn, nnz_stream=nnz_mk,
                    dpe_size=self.dpe_size, max_dpes=self.max_dpes,
                    bandwidth=self.bandwidth, pipeline_depth=pd,
                )
            elif df == DataflowType.MK_STATIONARY:
                cfg = DataflowConfig(
                    dataflow=df, M=shape.M, K=shape.K, N=shape.N,
                    nnz_stat=nnz_mk, nnz_stream=nnz_kn,
                    dpe_size=self.dpe_size, max_dpes=self.max_dpes,
                    bandwidth=self.bandwidth, pipeline_depth=pd,
                )
            else:  # NO_LOCAL_REUSE
                cfg = DataflowConfig(
                    dataflow=df, M=shape.M, K=shape.K, N=shape.N,
                    nnz_stat=nnz_kn, nnz_stream=nnz_mk,
                    dpe_size=self.dpe_size, max_dpes=self.max_dpes,
                    bandwidth=self.bandwidth, pipeline_depth=pd,
                )
            configs[df.name] = cfg
        return configs

    # ─────────────────────────────────────────── DPE size DSE
    def dpe_size_dse(
        self,
        shape: GEMMShape,
        sparsity_mk: float,
        sparsity_kn: float,
        dpe_sizes: Optional[List[int]] = None,
    ) -> Dict[int, SimMetrics]:
        """
        Design-space exploration over Flex-DPE sizes.
        Reproduces Fig. 9 analysis.
        """
        if dpe_sizes is None:
            dpe_sizes = [4, 8, 16, 32, 64, 128, 256, 512]

        results = {}
        for k in dpe_sizes:
            sim = SIGMASim(dpe_size=k, max_dpes=self.max_dpes,
                           bandwidth=self.bandwidth)
            mk = random_unstructured_sparsity(shape.M, shape.K, sparsity_mk,
                                              seed=self.seed)
            kn = random_unstructured_sparsity(shape.K, shape.N, sparsity_kn,
                                              seed=self.seed + 1)
            results[k] = sim.run(mk, kn, verify=True)
        return results

    # ─────────────────────────────────────────── custom workload
    def profile_custom(
        self,
        M: int, K: int, N: int,
        sparsity_mk: float = 0.0,
        sparsity_kn: float = 0.0,
        label: str = "custom",
    ) -> BenchmarkResult:
        """
        Profile a custom (non-paper) workload.
        This is the main entry point for the extendability requirement.
        """
        shape = GEMMShape(M, K, N, label)
        return self.run_single(shape, sparsity_mk, sparsity_kn,
                               workload_name=label)

    # ─────────────────────────────────────────── reporting
    def print_report(self, results: List[BenchmarkResult]) -> None:
        """Print a formatted comparison table."""
        header = (f"{'Workload':<12} {'M':>6} {'K':>6} {'N':>6} "
                  f"{'Sp_MK':>6} {'Sp_KN':>6} "
                  f"{'SIGMA_cyc':>10} {'TPU_cyc':>10} "
                  f"{'Speedup':>8} {'S_eff':>7} {'T_eff':>7}")
        print(header)
        print("─" * len(header))
        for r in results:
            d = r.to_dict()
            print(f"{d['workload']:<12} {d['M']:>6} {d['K']:>6} {d['N']:>6} "
                  f"{d['sparsity_mk']:>6.0%} {d['sparsity_kn']:>6.0%} "
                  f"{d['sigma_total_cycles']:>10} {d['tpu_total_cycles']:>10} "
                  f"{d['speedup']:>8.2f}x "
                  f"{d['sigma_overall_eff']:>7.1%} "
                  f"{d['tpu_overall_eff']:>7.1%}")

    def print_sparsity_sweep(self, sweep: SparsitySweepResult) -> None:
        print(f"\nSparsity sweep: {sweep.workload_name} {sweep.shape}")
        print(f"{'Sparsity':>10} {'SIGMA_eff':>10} {'TPU_eff':>10} {'Speedup':>10}")
        print("─" * 44)
        for sp, se, te, spd in zip(
            sweep.sparsity_levels,
            sweep.sigma_efficiencies,
            sweep.tpu_efficiencies,
            sweep.speedups
        ):
            print(f"{sp:>10.0%} {se:>10.1%} {te:>10.1%} {spd:>10.2f}x")


# ─────────────────────────────────────────────────────────────────────────────
# Convenience function
# ─────────────────────────────────────────────────────────────────────────────

def compare_sigma_vs_tpu(
    M: int, K: int, N: int,
    sparsity_mk: float = 0.0,
    sparsity_kn: float = 0.0,
    dpe_size: int = 64,
    max_dpes: int = 128,
    bandwidth: int = 128,
) -> Tuple[SimMetrics, SimMetrics]:
    """
    Quick comparison of SIGMA vs TPU for a single GEMM.
    Returns (sigma_metrics, tpu_metrics).
    """
    sim = SIGMASim(dpe_size=dpe_size, max_dpes=max_dpes, bandwidth=bandwidth)
    mk  = random_unstructured_sparsity(M, K, sparsity_mk, seed=0)
    kn  = random_unstructured_sparsity(K, N, sparsity_kn, seed=1)
    sigma_m = sim.run(mk, kn, verify=True)
    tpu_m   = sim.tpu_baseline(M, K, N, sparsity_mk, sparsity_kn)
    return sigma_m, tpu_m
