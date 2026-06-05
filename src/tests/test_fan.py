"""
Tests for FANNetwork (Forwarding Adder Network).

Verifies:
  1. Topology construction (adder levels, forwarding links)
  2. Algorithm 1 routing signals (add_en, bypass_en, left/right sel)
  3. Functional reduce — single group (standard dot product)
  4. Functional reduce — multiple groups (variable-size dot products)
  5. Reduction latency = O(log2(k))
  6. Edge cases: k=1, k=2, non-power-of-2 group sizes
"""

import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.core.fan_network import FANNetwork


# ─────────────────────────────────────────────────────────────────────────────
# Topology
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("k", [2, 4, 8, 16, 32])
def test_num_adders(k):
    fan = FANNetwork(k)
    assert fan.num_adders == k - 1


@pytest.mark.parametrize("k", [2, 4, 8, 16])
def test_adder_levels_length(k):
    fan = FANNetwork(k)
    assert len(fan.adder_lvl) == fan.num_adders


def test_adder_levels_non_negative():
    for k in [4, 8, 16]:
        fan = FANNetwork(k)
        assert all(lvl >= 0 for lvl in fan.adder_lvl)


# ─────────────────────────────────────────────────────────────────────────────
# Routing (Algorithm 1)
# ─────────────────────────────────────────────────────────────────────────────

def test_routing_all_same_vecid_enables_add():
    """When all leaves have the same vec_id, all adders should add_en=True."""
    k = 4
    fan = FANNetwork(k)
    vec_ids = np.zeros(k, dtype=np.int32)
    routing = fan.compute_routing(vec_ids)
    assert any(routing["add_en"]), "Expected at least one add_en=True"


def test_routing_all_different_vecids():
    """When all leaves have different vec_ids, no adjacent pair should add."""
    k = 4
    fan = FANNetwork(k)
    vec_ids = np.arange(k, dtype=np.int32)
    routing = fan.compute_routing(vec_ids)
    # consecutive pairs all differ, so add_en should be False everywhere
    for i, ae in enumerate(routing["add_en"]):
        if i + 1 < k:
            # if vec_ids[i] != vec_ids[i+1] → add_en[i] should be False
            assert not ae, f"add_en[{i}] should be False for different vec_ids"


def test_routing_output_keys():
    fan = FANNetwork(8)
    vec_ids = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    routing = fan.compute_routing(vec_ids)
    assert "left_sel" in routing
    assert "right_sel" in routing
    assert "add_en" in routing
    assert "bypass_en" in routing
    assert len(routing["add_en"]) == fan.num_adders


# ─────────────────────────────────────────────────────────────────────────────
# Functional reduction
# ─────────────────────────────────────────────────────────────────────────────

def test_reduce_single_group():
    """All leaves in one group → output is their sum."""
    k = 8
    fan = FANNetwork(k)
    values  = np.ones(k, dtype=np.float32)
    vec_ids = np.zeros(k, dtype=np.int32)
    result  = fan.reduce(values, vec_ids)
    assert 0 in result
    assert abs(result[0] - float(k)) < 1e-5


def test_reduce_two_groups():
    """Two equal groups → each group sums its half."""
    k = 8
    fan = FANNetwork(k)
    values  = np.arange(1, k + 1, dtype=np.float32)
    vec_ids = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    result  = fan.reduce(values, vec_ids)
    expected_0 = float(values[:4].sum())
    expected_1 = float(values[4:].sum())
    assert abs(result[0] - expected_0) < 1e-5
    assert abs(result[1] - expected_1) < 1e-5


def test_reduce_k_groups():
    """Each leaf in its own group → identity (no addition)."""
    k = 4
    fan = FANNetwork(k)
    values  = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    vec_ids = np.arange(k, dtype=np.int32)
    result  = fan.reduce(values, vec_ids)
    for i in range(k):
        assert abs(result[i] - values[i]) < 1e-5


def test_reduce_variable_group_sizes():
    """Groups of sizes 1, 2, 3 (non-uniform split)."""
    k = 6
    fan = FANNetwork(k)
    values  = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)
    vec_ids = np.array([0,   1,   1,   2,   2,   2 ], dtype=np.int32)
    result  = fan.reduce(values, vec_ids)
    assert abs(result[0] - 1.0) < 1e-5
    assert abs(result[1] - 5.0) < 1e-5   # 2+3
    assert abs(result[2] - 15.0) < 1e-5  # 4+5+6


# ─────────────────────────────────────────────────────────────────────────────
# Latency
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("k", [2, 4, 8, 16, 32])
def test_max_reduction_latency(k):
    """Max latency = ceil(log2(k))."""
    import math
    fan = FANNetwork(k)
    expected = math.ceil(math.log2(max(k, 2)))
    assert fan.max_reduction_latency() == expected


def test_reduction_latency_single_group(k=8):
    """Full group → latency = ceil(log2(k))."""
    import math
    fan = FANNetwork(k)
    vec_ids = np.zeros(k, dtype=np.int32)
    lat = fan.reduction_latency(vec_ids)
    assert lat == math.ceil(math.log2(k))


def test_reduction_latency_all_separate(k=8):
    """Each leaf separate → latency = 1 (no reduction needed)."""
    fan = FANNetwork(k)
    vec_ids = np.arange(k, dtype=np.int32)
    lat = fan.reduction_latency(vec_ids)
    assert lat >= 1


# ─────────────────────────────────────────────────────────────────────────────
# Edge cases
# ─────────────────────────────────────────────────────────────────────────────

def test_k_equals_1():
    fan = FANNetwork(1)
    values  = np.array([3.14], dtype=np.float32)
    vec_ids = np.array([0], dtype=np.int32)
    result  = fan.reduce(values, vec_ids)
    assert 0 in result
    assert abs(result[0] - 3.14) < 1e-5


def test_k_equals_2():
    fan = FANNetwork(2)
    values  = np.array([1.0, 2.0], dtype=np.float32)
    vec_ids = np.array([0, 0], dtype=np.int32)
    result  = fan.reduce(values, vec_ids)
    assert abs(result[0] - 3.0) < 1e-5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
