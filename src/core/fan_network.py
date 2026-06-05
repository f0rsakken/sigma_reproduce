"""
Forwarding Adder Network (FAN) — SIGMA's reduction network (paper Sec. IV-A2).

Key properties:
  - k-input adder tree producing variable-sized dot-products simultaneously
  - O(log2(k)) reduction cycles regardless of dot-product sizes
  - Forwarding links allow non-power-of-2 group sizes without inefficiency
  - Outperforms MAERI's ART: 10% area / 31% power overhead at 512-PE vs
    ART's 92% / 86% (paper Fig. 6b)

Topology (Algorithm 1 from paper):
  - k leaf nodes (vecIDs 0..k-1) connect to level-0 adders
  - Adder i at level L has forwarding links to adders at distances 2^j (j=1..L-1)
  - If vecID[adderID] == vecID[adderID+1]: accumulate (add_En)
  - If level==0 and IDs differ: bypass to next adder
  - Otherwise: select forwarding wire via left_sel / right_sel

vecID assignment: each leaf's vecID identifies which output accumulator it
belongs to (i.e., which dot-product it contributes to).
"""

import numpy as np
from math import ceil, log2
from typing import Dict, List, Tuple, Optional


class FANNetwork:
    """
    Forwarding Adder Network simulation model.

    Parameters
    ----------
    k : number of multiplier outputs (PE count in one Flex-DPE)
    """

    def __init__(self, k: int):
        assert k >= 1
        self.k = k
        self.num_adders = max(k - 1, 1)
        self.max_levels = ceil(log2(max(k, 2)))

        # adderLvl[i]: level of adder i (0 = leaf-adjacent, max_levels = root)
        self.adder_lvl = self._compute_adder_levels()

    # ------------------------------------------------------------------ topology
    def _compute_adder_levels(self) -> List[int]:
        """
        Assign tree levels to adder IDs following FAN topology.
        adder 0 is the leftmost (level 0), adder k-2 is the root.
        Level is determined by the trailing-zero count of (adderID + 1).
        """
        levels = []
        for i in range(self.num_adders):
            n = i + 1
            lvl = 0
            while n % 2 == 0 and lvl < self.max_levels:
                lvl += 1
                n //= 2
            levels.append(min(lvl, self.max_levels))
        return levels

    # ------------------------------------------------------------------ routing (Algorithm 1)
    def compute_routing(self, vec_ids: np.ndarray) -> Dict[str, List]:
        """
        Implement Algorithm 1 (Simplified FAN Input Select Routing) from the paper.

        Parameters
        ----------
        vec_ids : shape (k,) — which output group each leaf belongs to

        Returns
        -------
        routing dict with keys: left_sel, right_sel, add_en, bypass_en
        """
        k = self.k
        na = self.num_adders
        # Pad vec_ids to k if needed
        v = np.array(vec_ids, dtype=np.int32)
        if len(v) < k:
            v = np.concatenate([v, np.full(k - len(v), -1, dtype=np.int32)])

        left_sel  = [0] * na
        right_sel = [0] * na
        add_en    = [False] * na
        bypass_en = [False] * na

        for i in range(na):
            lvl = self.adder_lvl[i]

            # check if two adjacent leaves have the same vecID → accumulate
            if i + 1 < k and v[i] == v[i + 1] and v[i] >= 0:
                add_en[i] = True

            if lvl == 0:
                # leaf-level adder: bypass if neighbors differ
                if i + 1 < k and v[i] != v[i + 1]:
                    bypass_en[i] = True
            elif lvl >= 1:
                # search left forwarding link
                for j in range(1, lvl + 1):
                    dist = 2 ** j
                    left_idx = i - dist
                    if left_idx >= 0 and v[left_idx] != v[i]:
                        left_sel[i] = j
                        break

                # search right forwarding link
                for j in range(1, lvl + 1):
                    dist = 2 ** j
                    right_idx = i + dist + 1
                    if right_idx < k and v[right_idx] != v[i]:
                        right_sel[i] = j
                        break

        return {
            "left_sel":  left_sel,
            "right_sel": right_sel,
            "add_en":    add_en,
            "bypass_en": bypass_en,
        }

    # ------------------------------------------------------------------ functional reduce
    def reduce(
        self,
        values: np.ndarray,
        vec_ids: np.ndarray
    ) -> Dict[int, float]:
        """
        Functionally reduce values grouped by vec_id.

        Parameters
        ----------
        values  : shape (k,) — partial products from multipliers
        vec_ids : shape (k,) — group ID for each partial product

        Returns
        -------
        {vec_id: accumulated_sum}
        """
        assert len(values) == len(vec_ids)
        result: Dict[int, float] = {}
        for vid, val in zip(vec_ids, values):
            if int(vid) < 0:
                continue
            result[int(vid)] = result.get(int(vid), 0.0) + float(val)
        return result

    # ------------------------------------------------------------------ latency
    def reduction_latency(self, vec_ids: np.ndarray) -> int:
        """
        Cycles needed for FAN reduction = ceil(log2(max_group_size)).
        Bounded by ceil(log2(k)) — the full tree depth.
        """
        if len(vec_ids) == 0:
            return 0
        unique, counts = np.unique(vec_ids[vec_ids >= 0], return_counts=True)
        if len(counts) == 0:
            return 0
        max_grp = int(counts.max())
        return max(1, ceil(log2(max(max_grp, 2))))

    def max_reduction_latency(self) -> int:
        """Worst-case (all leaves in one group): ceil(log2(k))."""
        return ceil(log2(max(self.k, 2)))

    # ------------------------------------------------------------------ area/power
    def area_cost(self) -> Dict[str, int]:
        return {
            "num_adders": self.num_adders,
            "max_levels": self.max_levels,
        }

    def __repr__(self) -> str:
        return (f"FANNetwork(k={self.k}, adders={self.num_adders}, "
                f"depth={self.max_levels})")
