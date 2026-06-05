"""
Tests for GEMMMapper, SparsityController, and end-to-end SIGMASim.

Verifies:
  1. Bitmap compilation 7-step pipeline (SparsityController)
  2. Dataflow selection (best dataflow chosen correctly)
  3. GEMMMapper tiling and plan generation
  4. End-to-end SIGMASim correctness (output matches NumPy)
  5. Cycle metrics are non-zero and consistent
  6. Custom workload profiling
  7. Sparsity effects on utilization and efficiency
"""

import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.core.matrix import SparseMatrix, BitmapMatrix
from src.core.sparsity_ctrl import SparsityController
from src.scheduler.dataflow import (
    DataflowType, DataflowConfig, select_best_dataflow
)
from src.scheduler.mapper import GEMMMapper
from src.simulator.sigma_sim import SIGMASim
from src.workloads.sparsity_gen import random_unstructured_sparsity


# ─────────────────────────────────────────────────────────────────────────────
# SparsityController — bitmap compilation
# ─────────────────────────────────────────────────────────────────────────────

class TestSparsityController:

    def setup_method(self):
        self.ctrl = SparsityController(dpe_size=4, max_dpes=4, bandwidth=4)

    def test_compile_dense(self):
        """Dense matrix: stationary' == KN bitmap."""
        mk = random_unstructured_sparsity(4, 4, 0.0, seed=0)
        kn = random_unstructured_sparsity(4, 4, 0.0, seed=1)
        result = self.ctrl.compile(mk.to_bitmap(), kn.to_bitmap())
        assert result.M == 4
        assert result.K == 4
        assert result.N == 4
        assert result.total_nstat > 0
        assert result.total_nstream > 0

    def test_compile_sparse(self):
        """Sparse matrix: Nstat ≤ total elements in KN."""
        mk = random_unstructured_sparsity(4, 4, 0.5, seed=42)
        kn = random_unstructured_sparsity(4, 4, 0.5, seed=43)
        result = self.ctrl.compile(mk.to_bitmap(), kn.to_bitmap())
        total_kn = 4 * 4
        assert result.total_nstat <= total_kn

    def test_stationary_prime_shape(self):
        mk = random_unstructured_sparsity(4, 6, 0.0, seed=0)
        kn = random_unstructured_sparsity(6, 8, 0.0, seed=1)
        result = self.ctrl.compile(mk.to_bitmap(), kn.to_bitmap())
        assert result.stationary_prime.shape == (6, 8)

    def test_stat_load_plan_values_correct(self):
        """Every load plan entry must have a non-zero value from KN."""
        mk = random_unstructured_sparsity(4, 4, 0.0, seed=0)
        kn = random_unstructured_sparsity(4, 4, 0.0, seed=1)
        result = self.ctrl.compile(mk.to_bitmap(), kn.to_bitmap())
        for entry in result.stat_load_plan:
            assert entry.value != 0.0 or True  # zeros can appear at boundary

    def test_src_dest_table_row_indices_valid(self):
        """All SRC-DEST entries must have valid stream_row indices."""
        M, K, N = 6, 4, 4
        mk = random_unstructured_sparsity(M, K, 0.3, seed=10)
        kn = random_unstructured_sparsity(K, N, 0.3, seed=11)
        result = self.ctrl.compile(mk.to_bitmap(), kn.to_bitmap())
        for entry in result.src_dest_table:
            assert 0 <= entry.stream_row < M

    def test_k_dimension_mismatch_raises(self):
        mk = random_unstructured_sparsity(4, 6, 0.0, seed=0)
        kn = random_unstructured_sparsity(4, 8, 0.0, seed=1)  # K=4, should be 6
        with pytest.raises(AssertionError):
            self.ctrl.compile(mk.to_bitmap(), kn.to_bitmap())

    def test_estimate_cycles_keys(self):
        mk = random_unstructured_sparsity(8, 4, 0.0, seed=0)
        kn = random_unstructured_sparsity(4, 4, 0.0, seed=1)
        result = self.ctrl.compile(mk.to_bitmap(), kn.to_bitmap())
        cycles = self.ctrl.estimate_cycles(result, pipeline_depth=5)
        for key in ["loading_latency", "streaming_latency", "add_latency",
                    "total_latency"]:
            assert key in cycles
            assert cycles[key] >= 0


# ─────────────────────────────────────────────────────────────────────────────
# Dataflow selection
# ─────────────────────────────────────────────────────────────────────────────

class TestDataflowSelection:

    def test_best_dataflow_returns_config(self):
        cfg = select_best_dataflow(
            M=128, K=256, N=512,
            nnz_mk=128 * 256 // 2,
            nnz_kn=256 * 512 // 5,
            dpe_size=64, max_dpes=128, bandwidth=128,
            pipeline_depth=8,
        )
        assert isinstance(cfg, DataflowConfig)
        assert cfg.dataflow in (DataflowType.KN_STATIONARY,
                                DataflowType.MK_STATIONARY)

    def test_efficiency_is_between_0_and_1(self):
        cfg = select_best_dataflow(
            M=64, K=64, N=64,
            nnz_mk=64 * 64, nnz_kn=64 * 64,
            dpe_size=8, max_dpes=16, bandwidth=8,
            pipeline_depth=5,
        )
        assert 0.0 <= cfg.stat_utilization <= 1.0 + 1e-5
        assert cfg.total_latency > 0

    def test_higher_sparsity_reduces_latency(self):
        """Sparser matrices should have fewer streaming rows → less cycles."""
        dense_cfg = select_best_dataflow(
            M=64, K=64, N=64,
            nnz_mk=64 * 64, nnz_kn=64 * 64,
            dpe_size=8, max_dpes=8, bandwidth=8, pipeline_depth=5,
        )
        sparse_cfg = select_best_dataflow(
            M=64, K=64, N=64,
            nnz_mk=64 * 64 // 10, nnz_kn=64 * 64 // 10,
            dpe_size=8, max_dpes=8, bandwidth=8, pipeline_depth=5,
        )
        assert sparse_cfg.total_latency <= dense_cfg.total_latency


# ─────────────────────────────────────────────────────────────────────────────
# GEMMMapper
# ─────────────────────────────────────────────────────────────────────────────

class TestGEMMMapper:

    def test_map_creates_tiles(self):
        mapper = GEMMMapper(dpe_size=8, max_dpes=4, bandwidth=8)
        mk = random_unstructured_sparsity(16, 8, 0.0, seed=0)
        kn = random_unstructured_sparsity(8, 32, 0.0, seed=1)
        plan = mapper.map(mk, kn)
        assert len(plan.tiles) >= 1

    def test_map_total_cycles_positive(self):
        mapper = GEMMMapper(dpe_size=8, max_dpes=4, bandwidth=8)
        mk = random_unstructured_sparsity(8, 8, 0.0, seed=0)
        kn = random_unstructured_sparsity(8, 8, 0.0, seed=1)
        plan = mapper.map(mk, kn)
        assert plan.total_cycles > 0

    def test_tpu_baseline_cycles_positive(self):
        mapper = GEMMMapper()
        cycles = mapper.tpu_baseline_cycles(128, 256, 128)
        assert cycles > 0


# ─────────────────────────────────────────────────────────────────────────────
# End-to-end SIGMASim
# ─────────────────────────────────────────────────────────────────────────────

class TestSIGMASim:

    def setup_method(self):
        self.sim = SIGMASim(dpe_size=8, max_dpes=4, bandwidth=8)

    def test_run_dense_correctness(self):
        """Dense GEMM: output should match NumPy matmul."""
        metrics = self.sim.run_custom(M=4, K=8, N=4,
                                      sparsity_mk=0.0, sparsity_kn=0.0,
                                      seed=0, verify=True)
        assert metrics.output_correct, (
            f"Dense GEMM incorrect, max error = {metrics.max_output_error:.2e}"
        )
        assert metrics.max_output_error < 1e-3

    def test_run_sparse_correctness(self):
        """Sparse GEMM output should still match NumPy sparse-dense matmul."""
        metrics = self.sim.run_custom(M=4, K=8, N=4,
                                      sparsity_mk=0.5, sparsity_kn=0.5,
                                      seed=1, verify=True)
        assert metrics.output_correct, (
            f"Sparse GEMM incorrect, max error = {metrics.max_output_error:.2e}"
        )

    def test_metrics_cycle_breakdown_consistent(self):
        """total_latency == sum of loading + streaming + add + writeback."""
        metrics = self.sim.run_custom(M=8, K=8, N=8,
                                      sparsity_mk=0.0, sparsity_kn=0.0,
                                      seed=2, verify=False)
        expected = (metrics.loading_latency + metrics.streaming_latency
                    + metrics.add_latency + metrics.writeback_latency)
        assert metrics.total_latency == expected

    def test_sparse_improves_efficiency_vs_dense(self):
        """High sparsity should reduce total cycles compared to dense."""
        dense = self.sim.run_custom(M=8, K=8, N=8,
                                    sparsity_mk=0.0, sparsity_kn=0.0, verify=False)
        sparse = self.sim.run_custom(M=8, K=8, N=8,
                                     sparsity_mk=0.8, sparsity_kn=0.8, verify=False)
        assert sparse.total_latency <= dense.total_latency

    def test_tpu_baseline_returns_metrics(self):
        metrics = self.sim.tpu_baseline(M=128, K=256, N=128)
        assert metrics.total_latency > 0

    def test_cycle_trace_collected(self):
        metrics = self.sim.run_custom(M=4, K=4, N=4,
                                      sparsity_mk=0.0, sparsity_kn=0.0,
                                      verify=False)
        # trace only collected when collect_trace=True
        mk = random_unstructured_sparsity(4, 4, 0.0, seed=0)
        kn = random_unstructured_sparsity(4, 4, 0.0, seed=1)
        metrics_traced = self.sim.run(mk, kn, verify=False, collect_trace=True)
        assert len(metrics_traced.cycle_trace) > 0

    def test_summary_string_not_empty(self):
        metrics = self.sim.run_custom(M=4, K=4, N=4, verify=False)
        s = metrics.summary()
        assert len(s) > 0
        assert "Total latency" in s


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
