"""
GEMM dimensions from DNN training workloads benchmarked in the SIGMA paper
(paper Fig. 1b and Sec. II).

Workloads:
  GNMT        : Google Neural Machine Translation (8-layer LSTM, WMT German-English)
  Transformer : 324M parameter Transformer (language understanding)
  NCF         : Neural Collaborative Filtering
  DeepBench   : Baidu DeepBench general workloads

Each WorkloadSpec holds (M, K, N) tuples for representative GEMM kernels,
along with observed weight and activation sparsity ranges from the paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class GEMMShape:
    """One GEMM kernel: MK × KN = MN."""
    M: int
    K: int
    N: int
    label: str = ""

    def dense_flops(self) -> int:
        return 2 * self.M * self.K * self.N

    def __repr__(self) -> str:
        return f"({self.M}, {self.K}, {self.N})"


@dataclass
class WorkloadSpec:
    name: str
    application: str
    gemm_shapes: List[GEMMShape]

    # observed sparsity ranges during DNN training (from paper Sec. II)
    weight_sparsity_range:     Tuple[float, float] = (0.0, 0.0)
    activation_sparsity_range: Tuple[float, float] = (0.0, 0.0)

    # representative single sparsity values used for benchmarking
    weight_sparsity:     float = 0.0
    activation_sparsity: float = 0.0

    def total_dense_flops(self) -> int:
        return sum(s.dense_flops() for s in self.gemm_shapes)


# ─────────────────────────────────────────────────────────────────────────────
# Workload definitions — dimensions from paper Fig. 1b
# ─────────────────────────────────────────────────────────────────────────────

WORKLOADS: List[WorkloadSpec] = [
    WorkloadSpec(
        name="GNMT",
        application="Machine Translation",
        gemm_shapes=[
            GEMMShape(128,  2048, 4096, "GNMT-128"),
            GEMMShape(320,  3072, 4096, "GNMT-320"),
            GEMMShape(1632, 36548, 1024, "GNMT-1632"),
            GEMMShape(2048, 4096, 32,   "GNMT-2048"),
        ],
        weight_sparsity_range=(0.80, 0.90),
        activation_sparsity_range=(0.10, 0.50),
        weight_sparsity=0.90,
        activation_sparsity=0.30,
    ),
    WorkloadSpec(
        name="Transformer",
        application="Language Understanding",
        gemm_shapes=[
            GEMMShape(31999, 1024, 84,   "Transformer-31999"),
            GEMMShape(84,    1024, 4096, "Transformer-84"),
        ],
        weight_sparsity_range=(0.70, 0.80),
        activation_sparsity_range=(0.10, 0.50),
        weight_sparsity=0.80,
        activation_sparsity=0.30,
    ),
    WorkloadSpec(
        name="NCF",
        application="Collaborative Filtering",
        gemm_shapes=[
            GEMMShape(2048, 1,   128,  "NCF-2048"),
            GEMMShape(256,  256, 2048, "NCF-256"),
        ],
        weight_sparsity_range=(0.0, 0.0),
        activation_sparsity_range=(0.10, 0.50),
        weight_sparsity=0.0,
        activation_sparsity=0.30,
    ),
    WorkloadSpec(
        name="DeepBench",
        application="General DNN Workloads",
        gemm_shapes=[
            GEMMShape(1024, 16,   500000, "DB-1024-16-500k"),
            GEMMShape(35,   8457, 2560,   "DB-35-8457-2560"),
        ],
        weight_sparsity_range=(0.0, 0.70),
        activation_sparsity_range=(0.10, 0.50),
        weight_sparsity=0.50,
        activation_sparsity=0.30,
    ),
    WorkloadSpec(
        name="BERT",
        application="Transformer Language Model",
        # BERT-Base: hidden=768, intermediate=3072, batch=16, seq_len=128 → M=2048
        gemm_shapes=[
            GEMMShape(2048, 768,  768,  "BERT-attn-proj"),    # QKV projection per head
            GEMMShape(2048, 768,  3072, "BERT-ffn-expand"),   # FFN first layer
            GEMMShape(2048, 3072, 768,  "BERT-ffn-contract"), # FFN second layer
        ],
        weight_sparsity_range=(0.0, 0.90),
        activation_sparsity_range=(0.10, 0.50),
        weight_sparsity=0.70,
        activation_sparsity=0.40,
    ),
    WorkloadSpec(
        name="ResNet50",
        application="Image Classification",
        # ResNet50: batch=32; layer4 7×7 spatial → M=32*7*7=1568
        gemm_shapes=[
            GEMMShape(1568, 512,  2048, "RN50-conv4-expand"),   # layer4 1×1 bottleneck expand
            GEMMShape(1568, 2048, 512,  "RN50-conv4-contract"), # layer4 1×1 bottleneck contract
            GEMMShape(32,   2048, 1000, "RN50-fc"),             # final classifier
        ],
        weight_sparsity_range=(0.0, 0.70),
        activation_sparsity_range=(0.30, 0.60),
        weight_sparsity=0.50,
        activation_sparsity=0.50,
    ),
]

# lookup table by name
_WORKLOAD_MAP = {w.name: w for w in WORKLOADS}


def get_workload(name: str) -> WorkloadSpec:
    if name not in _WORKLOAD_MAP:
        raise KeyError(f"Unknown workload '{name}'. Available: {list(_WORKLOAD_MAP)}")
    return _WORKLOAD_MAP[name]


def list_workloads() -> List[str]:
    return list(_WORKLOAD_MAP.keys())


def custom_workload(
    name: str,
    M: int, K: int, N: int,
    weight_sparsity: float = 0.0,
    activation_sparsity: float = 0.0,
) -> WorkloadSpec:
    """Create a single-shape custom workload for profiling."""
    return WorkloadSpec(
        name=name,
        application="Custom",
        gemm_shapes=[GEMMShape(M, K, N, name)],
        weight_sparsity=weight_sparsity,
        activation_sparsity=activation_sparsity,
    )
