"""
Flex-DPE (Flexible Dot Product Engine) — SIGMA's core compute unit (paper Sec. IV-A).

A k-sized Flex-DPE contains:
  - k multipliers arranged in a 1D substrate
  - Local input buffers (stationary values) and output buffers (partial sums)
  - Distribution network (Benes) for streaming input delivery
  - Reduction network (FAN) for partial-sum accumulation

The 1D layout allows it to mimic any 2D aspect ratio: one big dot-product
of size k, two of size k/2, sqrt(k) of size sqrt(k), etc.

Pipeline stages (1 cycle each):
  1. Benes distribution  → delivers streaming value to designated multipliers
  2. Multiply            → each PE computes partial product
  3..2+log2(k). FAN reduce → log2(k) levels of adder tree

Total pipeline depth = 2 + ceil(log2(k))
"""

import numpy as np
from math import ceil, log2
from typing import Dict, List, Optional, Tuple
from .benes_network import BenesNetwork
from .fan_network import FANNetwork


class FlexDPEState:
    """Holds runtime state for one Flex-DPE during simulation."""

    def __init__(self, k: int):
        self.k = k
        self.stationary_buf: np.ndarray = np.zeros(k, dtype=np.float32)
        self.stationary_valid: np.ndarray = np.zeros(k, dtype=np.int8)
        self.output_buf: Dict[int, float] = {}
        self.vec_ids: np.ndarray = np.full(k, -1, dtype=np.int32)


class FlexDPE:
    """
    Simulation model of one Flex-DPE unit.

    Parameters
    ----------
    k        : number of multipliers (PE count)
    dpe_id   : unique identifier within a Flex-DPU
    """

    PIPELINE_DIST  = 1   # Benes distribution
    PIPELINE_MULT  = 1   # multiplication

    def __init__(self, k: int, dpe_id: int = 0):
        self.k = k
        self.dpe_id = dpe_id
        self.benes = BenesNetwork(k)
        self.fan   = FANNetwork(k)
        self.pipeline_depth = (self.PIPELINE_DIST + self.PIPELINE_MULT
                               + self.fan.max_reduction_latency())
        self._state = FlexDPEState(k)

    # ------------------------------------------------------------------ load
    def load_stationary(
        self,
        values: np.ndarray,
        pe_indices: np.ndarray,
        vec_ids: np.ndarray
    ) -> None:
        """
        Load stationary values (unicast via distribution network).

        Parameters
        ----------
        values     : non-zero stationary values  (len = Nstat_this_dpe)
        pe_indices : which PE slot each value maps to  (len = Nstat_this_dpe)
        vec_ids    : output accumulator ID for each PE (len = Nstat_this_dpe)
        """
        s = self._state
        s.stationary_buf[:] = 0.0
        s.stationary_valid[:] = 0
        s.vec_ids[:] = -1
        s.output_buf = {}

        for val, pe, vid in zip(values, pe_indices, vec_ids):
            if pe < self.k:
                s.stationary_buf[pe] = float(val)
                s.stationary_valid[pe] = 1
                s.vec_ids[pe] = int(vid)

    # ------------------------------------------------------------------ stream + compute
    def stream_and_multiply(
        self,
        streaming_value: float,
        dest_pe_indices: List[int]
    ) -> Dict[int, float]:
        """
        Process one streaming element:
          1. Benes distributes it to dest_pe_indices
          2. Each active PE multiplies with its stationary value
          3. FAN reduces partial products grouped by vec_id

        Returns partial sums accumulated this cycle: {vec_id: partial_sum}
        """
        s = self._state
        k = self.k

        # Step 1: build distribution assignments {src: [dests]}
        # streaming_value is broadcast to all dest_pe_indices
        src = 0  # enters on wire 0
        assignments = {src: dest_pe_indices}
        routing = self.benes.compute_routing(assignments)

        # deliver streaming value to destination PEs
        distributed = np.zeros(k, dtype=np.float32)
        for pe in dest_pe_indices:
            if 0 <= pe < k:
                distributed[pe] = streaming_value

        # Step 2: multiply
        partial_products = distributed * s.stationary_buf  # element-wise

        # Step 3: FAN reduction — only accumulate PEs with valid stationary data
        active_mask = (s.stationary_valid == 1) & (np.array(dest_pe_indices * k) if False else
                       np.array([1 if i in dest_pe_indices else 0 for i in range(k)], dtype=np.int8))
        # simpler: just reduce all positions that have both a streaming value and stationary
        has_stream = np.zeros(k, dtype=np.int8)
        for pe in dest_pe_indices:
            if 0 <= pe < k:
                has_stream[pe] = 1

        active = (s.stationary_valid == 1) & (has_stream == 1)
        active_vals = partial_products.copy()
        active_vals[~active.astype(bool)] = 0.0

        results = self.fan.reduce(active_vals, s.vec_ids)
        return results

    # ------------------------------------------------------------------ functional GEMM
    def compute_gemm_tile(
        self,
        stationary_vec: np.ndarray,
        streaming_matrix: np.ndarray,
        vec_ids: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Compute a tile of GEMM using this Flex-DPE.

        stationary_vec   : shape (k,)  — one column/row loaded stationary
        streaming_matrix : shape (M, k) — M streaming vectors, each of length k
        vec_ids          : shape (k,)  — output ID per PE (default: all → output 0)

        Returns shape (M, max_vec_id+1): accumulated dot products
        """
        M, kk = streaming_matrix.shape
        assert kk <= self.k, f"streaming width {kk} > DPE size {self.k}"
        assert len(stationary_vec) <= self.k

        if vec_ids is None:
            vec_ids = np.zeros(kk, dtype=np.int32)

        k_eff = len(stationary_vec)
        pe_idx = np.arange(k_eff, dtype=np.int32)

        self.load_stationary(stationary_vec, pe_idx, vec_ids[:k_eff])

        max_vid = int(vec_ids[:k_eff].max()) + 1
        output = np.zeros((M, max_vid), dtype=np.float32)

        for m in range(M):
            for pe_i in range(k_eff):
                sv = float(streaming_matrix[m, pe_i])
                if sv == 0.0:
                    continue
                partial = self._state.stationary_buf[pe_i] * sv
                vid = int(self._state.vec_ids[pe_i])
                if vid >= 0:
                    output[m, vid] += partial

        return output

    # ------------------------------------------------------------------ cycle model
    def cycles_for_streaming(self, n_stream_rows: int) -> int:
        """
        Cycle count for streaming n_stream_rows elements through the pipeline.
        = n_stream_rows + (pipeline_depth - 1)  [pipeline fill + drain]
        """
        if n_stream_rows == 0:
            return 0
        return n_stream_rows + (self.pipeline_depth - 1)

    # ------------------------------------------------------------------ info
    def area_cost(self) -> Dict[str, int]:
        benes_cost = self.benes.area_cost()
        fan_cost   = self.fan.area_cost()
        return {
            "multipliers": self.k,
            "benes_switches": benes_cost["total_switches"],
            "fan_adders": fan_cost["num_adders"],
            "pipeline_depth": self.pipeline_depth,
        }

    def __repr__(self) -> str:
        return (f"FlexDPE(id={self.dpe_id}, k={self.k}, "
                f"pipeline_depth={self.pipeline_depth})")
