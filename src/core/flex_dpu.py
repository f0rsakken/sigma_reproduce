"""
Flex-DPU (Flexible Dot Product Unit) — a cluster of Flex-DPEs (paper Sec. IV-B).

Each GEMM operation reserves a contiguous group of Flex-DPEs to form a Flex-DPU.
Multiple Flex-DPUs can run in parallel on different GEMMs via the global NoC.

The NoC connecting Flex-DPEs uses simple switches at each Flex-DPE intersection
arranged in a 2D mesh.  Per-cycle bandwidth = number of unique elements that
can be transferred (design-time configurable).

Flex-DPU responsibilities:
  - Allocate n_dpe Flex-DPEs for one GEMM (computed by SparsityController)
  - Coordinate loading stationary values (unicast via Benes inside each DPE)
  - Coordinate streaming (multicast same streaming element to all DPEs in DPU)
  - Collect and merge output partial sums across DPEs
"""

import numpy as np
from math import ceil, log2
from typing import Dict, List, Optional, Tuple
from .flex_dpe import FlexDPE


class FlexDPU:
    """
    Flex-DPU: a dynamically allocated cluster of Flex-DPEs.

    Parameters
    ----------
    n_dpe    : number of Flex-DPEs in this DPU
    dpe_size : k — multipliers per Flex-DPE
    dpu_id   : identifier within the SIGMA engine
    """

    def __init__(self, n_dpe: int, dpe_size: int, dpu_id: int = 0):
        self.n_dpe = n_dpe
        self.k = dpe_size
        self.dpu_id = dpu_id
        self.total_pes = n_dpe * dpe_size

        self.dpes: List[FlexDPE] = [
            FlexDPE(k=dpe_size, dpe_id=i) for i in range(n_dpe)
        ]
        # NoC bandwidth: number of unique streaming elements per cycle
        self.noc_bandwidth = dpe_size  # same as SRAM read bandwidth

    # ------------------------------------------------------------------ load
    def load_stationary_partition(
        self,
        stationary_values: np.ndarray,   # 1D array, all stationary non-zeros
        stationary_k_idx: np.ndarray,    # K-dimension indices for each value
        output_col_ids: np.ndarray,      # which output column each value contributes to
    ) -> None:
        """
        Partition stationary non-zeros across Flex-DPEs and load them.

        Values are round-robin assigned to DPEs in slices of k.
        DPE i handles stationary_values[i*k : (i+1)*k].
        """
        k = self.k
        for dpe_i, dpe in enumerate(self.dpes):
            start = dpe_i * k
            end   = min(start + k, len(stationary_values))
            if start >= len(stationary_values):
                dpe.load_stationary(
                    np.array([], dtype=np.float32),
                    np.array([], dtype=np.int32),
                    np.array([], dtype=np.int32),
                )
                continue

            vals    = stationary_values[start:end]
            pe_idx  = np.arange(end - start, dtype=np.int32)
            vec_ids = output_col_ids[start:end]
            dpe.load_stationary(vals, pe_idx, vec_ids)

    # ------------------------------------------------------------------ stream + compute
    def process_streaming_element(
        self,
        streaming_value: float,
        dest_pe_map: Dict[int, List[int]]   # {dpe_index: [pe_indices_within_dpe]}
    ) -> Dict[int, float]:
        """
        Broadcast one streaming element to designated PEs across all DPEs.

        dest_pe_map: for each DPE, which PEs receive this streaming value.

        Returns merged {output_col_id: partial_sum} from all DPEs.
        """
        merged: Dict[int, float] = {}
        for dpe_i, dpe in enumerate(self.dpes):
            dest_pes = dest_pe_map.get(dpe_i, [])
            if not dest_pes:
                continue
            partials = dpe.stream_and_multiply(streaming_value, dest_pes)
            for vid, val in partials.items():
                merged[vid] = merged.get(vid, 0.0) + val
        return merged

    # ------------------------------------------------------------------ functional GEMM tile
    def compute_gemm_tile(
        self,
        stationary_mat: np.ndarray,   # shape (K, N_tile)  — stationary slice
        streaming_mat:  np.ndarray,   # shape (M_tile, K)  — streaming slice
    ) -> np.ndarray:
        """
        Compute one GEMM tile: streaming_mat @ stationary_mat = (M_tile, N_tile).

        Partitions N_tile columns across DPEs, each DPE handles k columns.
        """
        K, N_tile = stationary_mat.shape
        M_tile, K2 = streaming_mat.shape
        assert K == K2, f"K mismatch: {K} vs {K2}"

        output = np.zeros((M_tile, N_tile), dtype=np.float32)
        k = self.k

        # assign output columns to DPEs
        for dpe_i, dpe in enumerate(self.dpes):
            col_start = dpe_i * k
            col_end   = min(col_start + k, N_tile)
            if col_start >= N_tile:
                break

            stat_slice = stationary_mat[:, col_start:col_end]   # (K, cols_this_dpe)
            cols_this  = col_end - col_start

            # for each output column in this DPE: one dot-product of length K
            for c in range(cols_this):
                stat_col = stat_slice[:, c]           # (K,)
                vec_ids  = np.zeros(K, dtype=np.int32)  # all → output 0

                # compute M dot-products (one per streaming row)
                result = dpe.compute_gemm_tile(
                    stationary_vec=stat_col,
                    streaming_matrix=streaming_mat,
                    vec_ids=vec_ids,
                )
                output[:, col_start + c] = result[:, 0]

        return output

    # ------------------------------------------------------------------ cycle model
    def cycles_for_tile(
        self,
        n_stat: int,       # non-zeros in stationary slice
        n_stream_rows: int,  # effective streaming rows
        bandwidth: int,
    ) -> Dict[str, int]:
        """
        Cycle breakdown for one stationary-load + stream pass.

        Loading Latency  : ceil(n_stat / bandwidth)  — not overlapped
        Streaming Latency: n_stream_rows              — overlapped with compute
        Add Latency      : pipeline_depth - 1         — not overlapped
        Writeback        : 1 cycle

        Reference: paper Table II.
        """
        dpe = self.dpes[0]
        loading  = ceil(n_stat / max(bandwidth, 1))
        streaming = n_stream_rows
        add      = dpe.pipeline_depth - 1
        writeback = 1
        total    = loading + streaming + add + writeback
        return {
            "loading_latency":   loading,
            "streaming_latency": streaming,
            "add_latency":       add,
            "writeback_latency": writeback,
            "total_latency":     total,
        }

    # ------------------------------------------------------------------ area
    def area_cost(self) -> Dict[str, int]:
        per_dpe = self.dpes[0].area_cost()
        return {
            "n_dpe": self.n_dpe,
            "dpe_size_k": self.k,
            "total_pes": self.total_pes,
            "multipliers_total": self.n_dpe * per_dpe["multipliers"],
            "benes_switches_total": self.n_dpe * per_dpe["benes_switches"],
            "fan_adders_total": self.n_dpe * per_dpe["fan_adders"],
        }

    def __repr__(self) -> str:
        return (f"FlexDPU(id={self.dpu_id}, n_dpe={self.n_dpe}, "
                f"k={self.k}, total_pes={self.total_pes})")
