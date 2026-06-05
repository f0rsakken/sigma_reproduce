"""
Benes distribution network used inside SIGMA's Flex-DPE.

Key properties (paper Sec. IV-A1):
  - N-input, N-output non-blocking multistage network
  - 2*ceil(log2(N)) + 1 stages, each with N/2 switches
  - 2x2 latch-free switches: PASS (V), SWAP (D), BROADCAST (M=both)
  - O(1) distribution latency (pipelined, treated as 1 cycle)
  - Supports multicast: same value to multiple destinations simultaneously

For the simulation model we care about:
  1. Correct topology parameters (stages, switches/stage) for area/cost reporting
  2. Functional distribution: given src→[dest] assignments, deliver values correctly
  3. Routing bit computation for reporting

The exact per-stage wiring is abstracted — distribution is simulated directly
from the assignment table without traversing every switch, since the cycle count
is always O(1) regardless of routing details.
"""

import numpy as np
from math import ceil, log2
from typing import Dict, List, Tuple


PASS_THROUGH = 0   # V: top_in → top_out, bot_in → bot_out
SWAP         = 1   # D: top_in → bot_out, bot_in → top_out
BROADCAST    = 2   # M: selected_in → top_out AND bot_out


class BenesNetwork:
    """
    Simulation model of the Benes distribution network.

    Parameters
    ----------
    N : number of input/output ports (rounded up to next power-of-2 internally)
    """

    def __init__(self, N: int):
        if N <= 1:
            self.N = 1
            self.num_stages = 1
            self.switches_per_stage = 0
            self._assignments: Dict[int, List[int]] = {}
            return

        # round up to power-of-2
        self.N = 2 ** ceil(log2(N))
        self.num_stages = 2 * ceil(log2(self.N)) + 1
        self.switches_per_stage = self.N // 2

        self._assignments: Dict[int, List[int]] = {}

    # ──────────────────────────────────────────────── routing
    def compute_routing(
        self,
        assignments: Dict[int, List[int]]
    ) -> List[List[int]]:
        """
        Compute switch settings for src → [dest] assignments.

        Returns routing: list of per-stage lists of switch modes.
        The simplified routing sets BROADCAST for multicast sources and
        SWAP when src and dest reside on different switch ports.

        Parameters
        ----------
        assignments : {src_wire: [dest_wire, ...]}
        """
        if self.N <= 1:
            return []

        routing: List[List[int]] = [
            [PASS_THROUGH] * self.switches_per_stage
            for _ in range(self.num_stages)
        ]

        for src, dests in assignments.items():
            if not dests:
                continue
            is_multicast = len(dests) > 1
            src_mod = src % self.N

            for dest in dests:
                dest_mod = dest % self.N
                for stage in range(self.num_stages):
                    sw = src_mod // 2
                    if 0 <= sw < self.switches_per_stage:
                        if is_multicast:
                            routing[stage][sw] = BROADCAST
                        elif src_mod != dest_mod and (src_mod ^ 1) == dest_mod:
                            routing[stage][sw] = SWAP

        self._assignments = assignments
        return routing

    # ──────────────────────────────────────────────── functional distribution
    def distribute(
        self,
        values: Dict[int, float],
        routing: List[List[int]]
    ) -> Dict[int, float]:
        """
        Functionally simulate one distribution cycle.

        Rather than simulating every switch stage, we apply the assignment
        table directly: each destination wire receives the value of its
        assigned source.  This is correct because Benes is non-blocking
        (any permutation is achievable).

        Parameters
        ----------
        values  : {input_wire: value}
        routing : switch modes (used only for mode reporting; not applied here)

        Returns
        -------
        {output_wire: value}
        """
        if not self._assignments:
            # identity pass-through when no routing configured
            return dict(values)

        output: Dict[int, float] = {}
        for src, dests in self._assignments.items():
            src_val = values.get(src % self.N, 0.0)
            for dest in dests:
                output[dest % self.N] = src_val

        # wires not in assignments pass through unchanged
        for wire, val in values.items():
            w = wire % self.N
            if w not in output:
                output[w] = val

        return output

    # ──────────────────────────────────────────────── properties
    @property
    def distribution_latency(self) -> int:
        """O(1): 1 pipeline cycle for the entire distribution stage."""
        return 1

    def routing_bits(self, src: int, dest: int) -> int:
        """Naïve routing: abs(src_id − dest_id) (paper Sec. IV-E step vi)."""
        return abs(src - dest)

    def area_cost(self) -> Dict[str, int]:
        if self.N <= 1:
            return {"total_switches": 0, "num_stages": 0,
                    "switches_per_stage": 0}
        total = self.num_stages * self.switches_per_stage
        return {
            "total_switches": total,
            "num_stages": self.num_stages,
            "switches_per_stage": self.switches_per_stage,
        }

    def __repr__(self) -> str:
        return (f"BenesNetwork(N={self.N}, stages={self.num_stages}, "
                f"switches/stage={self.switches_per_stage})")
