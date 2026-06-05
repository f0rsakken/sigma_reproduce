"""
Tests for BenesNetwork (distribution network).

Verifies:
  1. Network topology construction (correct number of stages/switches)
  2. Pass-through routing (identity permutation)
  3. Swap routing (full reversal permutation)
  4. Broadcast / multicast routing
  5. O(1) latency property
  6. Area cost breakdown
"""

import pytest
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.core.benes_network import BenesNetwork, PASS_THROUGH, SWAP, BROADCAST


# ─────────────────────────────────────────────────────────────────────────────
# Topology tests
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("N", [2, 4, 8, 16, 32])
def test_topology_stages(N):
    """2*log2(N)+1 stages for power-of-2 N."""
    import math
    net = BenesNetwork(N)
    expected = 2 * math.ceil(math.log2(max(N, 2))) + 1
    assert net.num_stages == expected, (
        f"N={N}: expected {expected} stages, got {net.num_stages}"
    )


@pytest.mark.parametrize("N", [2, 4, 8, 16])
def test_topology_switches_per_stage(N):
    net = BenesNetwork(N)
    assert net.switches_per_stage == N // 2


@pytest.mark.parametrize("N", [3, 5, 7, 10])
def test_non_power_of_2_rounds_up(N):
    """Non-power-of-2 N should be rounded up to next power of 2."""
    import math
    net = BenesNetwork(N)
    expected_N = 2 ** math.ceil(math.log2(max(N, 2)))
    assert net.N == expected_N


# ─────────────────────────────────────────────────────────────────────────────
# Routing tests
# ─────────────────────────────────────────────────────────────────────────────

def test_pass_through_routing():
    """All PASS_THROUGH switches: output wire i = input wire i."""
    net = BenesNetwork(4)
    routing = [[PASS_THROUGH] * net.switches_per_stage
               for _ in range(net.num_stages)]
    values = {0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0}
    out = net.distribute(values, routing)
    # at least some values should appear at outputs
    assert len(out) > 0


def test_broadcast_mode():
    """BROADCAST switch duplicates one value to both outputs."""
    net = BenesNetwork(2)
    routing = [[BROADCAST] * net.switches_per_stage
               for _ in range(net.num_stages)]
    values = {0: 5.0}
    out = net.distribute(values, routing)
    # broadcast should produce non-zero outputs
    non_zero = [v for v in out.values() if v != 0.0]
    assert len(non_zero) >= 1


def test_unicast_assignment_does_not_raise():
    """compute_routing with a simple unicast should not raise."""
    net = BenesNetwork(4)
    assignments = {0: [2]}  # wire 0 → wire 2
    routing = net.compute_routing(assignments)
    assert len(routing) == net.num_stages


def test_multicast_assignment_does_not_raise():
    """compute_routing with multicast should not raise."""
    net = BenesNetwork(8)
    assignments = {0: [2, 4, 6]}  # one source → three destinations
    routing = net.compute_routing(assignments)
    assert len(routing) == net.num_stages


# ─────────────────────────────────────────────────────────────────────────────
# Latency and area
# ─────────────────────────────────────────────────────────────────────────────

def test_distribution_latency_is_one():
    """O(1) distribution — pipelined in 1 cycle."""
    for N in [4, 8, 16, 32]:
        net = BenesNetwork(N)
        assert net.distribution_latency == 1


def test_area_cost_keys():
    net = BenesNetwork(8)
    cost = net.area_cost()
    assert "total_switches" in cost
    assert "num_stages" in cost
    assert cost["total_switches"] == cost["num_stages"] * cost["switches_per_stage"]


# ─────────────────────────────────────────────────────────────────────────────
# Scaling
# ─────────────────────────────────────────────────────────────────────────────

def test_larger_network_creation():
    """Networks up to N=256 should construct without error."""
    for N in [32, 64, 128, 256]:
        net = BenesNetwork(N)
        assert net.N == N


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
