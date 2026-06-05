"""
Tests for FlexDPE and FlexDPU.

Verifies:
  1. Stationary loading (correct PE assignment)
  2. Stream-and-multiply (functional correctness vs dense matmul)
  3. Pipeline depth formula
  4. GEMM tile functional result matches NumPy reference
  5. FlexDPU composition and tile GEMM
  6. Cycle counting for streaming
"""

import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.core.flex_dpe import FlexDPE
from src.core.flex_dpu import FlexDPU


# ─────────────────────────────────────────────────────────────────────────────
# FlexDPE — unit tests
# ─────────────────────────────────────────────────────────────────────────────

def test_flex_dpe_pipeline_depth():
    """pipeline_depth = 2 + ceil(log2(k))."""
    import math
    for k in [4, 8, 16, 32, 64]:
        dpe = FlexDPE(k=k)
        expected = 2 + math.ceil(math.log2(max(k, 2)))
        assert dpe.pipeline_depth == expected, f"k={k}: {dpe.pipeline_depth} != {expected}"


def test_flex_dpe_load_stationary():
    """Loading stationary values updates PE buffer correctly."""
    k = 4
    dpe = FlexDPE(k=k)
    values  = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    pe_idx  = np.array([0, 1, 2, 3], dtype=np.int32)
    vec_ids = np.array([0, 0, 0, 0], dtype=np.int32)
    dpe.load_stationary(values, pe_idx, vec_ids)
    np.testing.assert_array_almost_equal(dpe._state.stationary_buf, values)


def test_flex_dpe_load_partial():
    """Loading only 2 out of 4 PEs leaves others as zero."""
    k = 4
    dpe = FlexDPE(k=k)
    values  = np.array([5.0, 7.0], dtype=np.float32)
    pe_idx  = np.array([1, 3], dtype=np.int32)
    vec_ids = np.array([0, 0], dtype=np.int32)
    dpe.load_stationary(values, pe_idx, vec_ids)
    assert dpe._state.stationary_buf[0] == 0.0
    assert dpe._state.stationary_buf[1] == 5.0
    assert dpe._state.stationary_buf[2] == 0.0
    assert dpe._state.stationary_buf[3] == 7.0


def test_flex_dpe_gemm_tile_dense():
    """Dense GEMM tile: result should match NumPy matmul."""
    k = 4
    M = 3
    dpe = FlexDPE(k=k)
    stat  = np.random.randn(k).astype(np.float32)
    stream = np.random.randn(M, k).astype(np.float32)
    vec_ids = np.zeros(k, dtype=np.int32)

    result = dpe.compute_gemm_tile(stat, stream, vec_ids)
    expected = (stream * stat[np.newaxis, :]).sum(axis=1)   # M dot products

    assert result.shape == (M, 1)
    np.testing.assert_allclose(result[:, 0], expected, rtol=1e-4)


def test_flex_dpe_gemm_tile_multiple_outputs():
    """Two separate groups → two independent dot products per streaming row."""
    k = 4
    M = 2
    dpe = FlexDPE(k=k)
    stat  = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    stream = np.array([[1.0, 1.0, 1.0, 1.0],
                       [2.0, 2.0, 2.0, 2.0]], dtype=np.float32)
    # PEs 0,1 → group 0; PEs 2,3 → group 1
    vec_ids = np.array([0, 0, 1, 1], dtype=np.int32)

    result = dpe.compute_gemm_tile(stat, stream, vec_ids)
    assert result.shape == (M, 2)

    # group 0: stat=[1,2], stream_row0=[1,1] → dot=3
    # group 1: stat=[3,4], stream_row0=[1,1] → dot=7
    np.testing.assert_allclose(result[0, 0], 3.0, rtol=1e-4)
    np.testing.assert_allclose(result[0, 1], 7.0, rtol=1e-4)


def test_flex_dpe_cycles_for_streaming():
    """cycles = n_rows + (pipeline_depth - 1)."""
    k = 8
    dpe = FlexDPE(k=k)
    for n in [1, 4, 10, 100]:
        expected = n + (dpe.pipeline_depth - 1)
        assert dpe.cycles_for_streaming(n) == expected


def test_flex_dpe_area_cost_keys():
    dpe = FlexDPE(k=16)
    cost = dpe.area_cost()
    assert "multipliers" in cost
    assert "benes_switches" in cost
    assert "fan_adders" in cost
    assert cost["multipliers"] == 16


# ─────────────────────────────────────────────────────────────────────────────
# FlexDPU — composition tests
# ─────────────────────────────────────────────────────────────────────────────

def test_flex_dpu_creation():
    dpu = FlexDPU(n_dpe=4, dpe_size=8)
    assert len(dpu.dpes) == 4
    assert dpu.total_pes == 32


def test_flex_dpu_gemm_tile_correctness():
    """FlexDPU tile GEMM should match NumPy reference."""
    n_dpe = 2
    k = 4
    dpu = FlexDPU(n_dpe=n_dpe, dpe_size=k)

    K, N_tile = k, 4
    M_tile = 3
    stat   = np.random.randn(K, N_tile).astype(np.float32)
    stream = np.random.randn(M_tile, K).astype(np.float32)

    result   = dpu.compute_gemm_tile(stat, stream)
    expected = stream @ stat  # (M_tile, N_tile)

    np.testing.assert_allclose(result, expected, rtol=1e-4,
                                err_msg="FlexDPU GEMM tile mismatch")


def test_flex_dpu_cycles_for_tile():
    dpu = FlexDPU(n_dpe=4, dpe_size=8)
    cyc = dpu.cycles_for_tile(n_stat=32, n_stream_rows=16, bandwidth=8)
    assert "total_latency" in cyc
    assert cyc["total_latency"] > 0


def test_flex_dpu_area_cost():
    dpu = FlexDPU(n_dpe=8, dpe_size=16)
    cost = dpu.area_cost()
    assert cost["n_dpe"] == 8
    assert cost["total_pes"] == 128


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
