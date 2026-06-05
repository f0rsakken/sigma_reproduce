"""
SIGMA simulator — main benchmark runner.

Usage:
  python src/run_benchmark.py                          # run all workloads
  python src/run_benchmark.py --workload BERT ResNet50 # select workloads
  python src/run_benchmark.py --breakdown              # per-phase cycle detail
  python src/run_benchmark.py --output report.md       # write markdown report
  python src/run_benchmark.py --custom 128 256 512     # custom GEMM (M K N)
  python src/run_benchmark.py --sparsity 0.8 0.5       # override sparsity (mk kn)
  python src/run_benchmark.py --sweep                  # sparsity sweep on GNMT
  python src/run_benchmark.py --dataflow               # dataflow comparison
  python src/run_benchmark.py --dse                    # DPE size design-space

Extendability (coding test requirement):
  To profile a new transformer model:
    python src/run_benchmark.py --custom M K N --sparsity SP_MK SP_KN
"""

import argparse
import sys
import os
from datetime import date

# allow running as `python src/run_benchmark.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval.benchmark import BenchmarkRunner, compare_sigma_vs_tpu, BenchmarkResult
from src.workloads.gemm_shapes import GEMMShape, WORKLOADS, list_workloads
from src.simulator.sigma_sim import SIGMASim
from typing import List, Optional


def parse_args():
    p = argparse.ArgumentParser(description="SIGMA Benchmark Runner")
    p.add_argument("--workload", nargs="+", metavar="NAME",
                   help="Select workload(s) by name (e.g. BERT ResNet50 GNMT). "
                        f"Available: {list_workloads()}")
    p.add_argument("--custom", nargs=3, type=int, metavar=("M", "K", "N"),
                   help="Run a custom GEMM (M K N)")
    p.add_argument("--sparsity", nargs=2, type=float,
                   metavar=("SP_MK", "SP_KN"), default=None,
                   help="Sparsity override for MK and KN matrices")
    p.add_argument("--breakdown", action="store_true",
                   help="Show per-phase cycle breakdown for each shape")
    p.add_argument("--output", metavar="FILE",
                   help="Write results to a markdown report file")
    p.add_argument("--sweep", action="store_true",
                   help="Run sparsity sweep on representative GNMT shape")
    p.add_argument("--dataflow", action="store_true",
                   help="Compare all three dataflows")
    p.add_argument("--dse", action="store_true",
                   help="DPE size design-space exploration")
    p.add_argument("--dpe-size", type=int, default=64)
    p.add_argument("--max-dpes", type=int, default=128)
    p.add_argument("--bandwidth", type=int, default=128)
    p.add_argument("--tpu-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def print_breakdown(results: List[BenchmarkResult]) -> None:
    """Print per-phase cycle breakdown for each result."""
    print("\n── Per-Phase Cycle Breakdown ──────────────────────────────────────────────────")
    print(f"{'Shape':<26} {'Load':>8} {'Stream':>8} {'Add':>8} {'WB':>5} {'Total':>8}")
    print("─" * 70)
    current_wl = None
    for r in results:
        if r.workload_name != current_wl:
            print(f"  [{r.workload_name}]")
            current_wl = r.workload_name
        m = r.sigma_metrics
        label = r.shape.label or str(r.shape)
        print(f"  {label:<24} {m.loading_latency:>8} {m.streaming_latency:>8} "
              f"{m.add_latency:>8} {m.writeback_latency:>5} {m.total_latency:>8}")


def write_markdown_report(
    results: List[BenchmarkResult],
    output_path: str,
    runner: BenchmarkRunner,
    breakdown: bool = False,
) -> None:
    """Write a markdown performance report to output_path."""
    today = date.today().isoformat()
    avg_speedup   = sum(r.speedup() for r in results) / len(results)
    avg_sigma_eff = sum(r.sigma_metrics.overall_efficiency for r in results) / len(results)
    avg_tpu_eff   = sum(r.tpu_metrics.overall_efficiency for r in results) / len(results)

    lines = [
        "# SIGMA Performance Benchmark Report",
        "",
        f"**Date:** {today}  ",
        f"**Hardware:** {runner.max_dpes} DPEs × k={runner.dpe_size}, "
        f"bandwidth={runner.bandwidth}, TPU {runner.tpu_size}×{runner.tpu_size}",
        "",
        "## Results",
        "",
        "| Workload | M | K | N | Sp_MK | Sp_KN | SIGMA_cyc | TPU_cyc | Speedup | S_eff | T_eff |",
        "|----------|--:|--:|--:|------:|------:|----------:|--------:|--------:|------:|------:|",
    ]
    for r in results:
        d = r.to_dict()
        lines.append(
            f"| {d['workload']} | {d['M']} | {d['K']} | {d['N']} "
            f"| {d['sparsity_mk']:.0%} | {d['sparsity_kn']:.0%} "
            f"| {d['sigma_total_cycles']} | {d['tpu_total_cycles']} "
            f"| {d['speedup']:.2f}x | {d['sigma_overall_eff']:.1%} "
            f"| {d['tpu_overall_eff']:.1%} |"
        )
    lines += [
        "",
        f"**Average speedup:** {avg_speedup:.2f}x  ",
        f"**Average SIGMA efficiency:** {avg_sigma_eff:.1%}  ",
        f"**Average TPU efficiency:** {avg_tpu_eff:.1%}",
        "",
    ]

    if breakdown:
        lines += [
            "## Per-Phase Cycle Breakdown",
            "",
            "| Shape | Workload | Load | Stream | Add | WB | Total |",
            "|-------|----------|-----:|-------:|----:|---:|------:|",
        ]
        for r in results:
            m = r.sigma_metrics
            label = r.shape.label or str(r.shape)
            lines.append(
                f"| {label} | {r.workload_name} "
                f"| {m.loading_latency} | {m.streaming_latency} "
                f"| {m.add_latency} | {m.writeback_latency} | {m.total_latency} |"
            )
        lines.append("")

    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nReport written to: {output_path}")


def run_all_workloads(runner: BenchmarkRunner, sparsity_override=None,
                      selected_names=None, breakdown=False, output=None):
    title = "Selected Workloads" if selected_names else "All Workloads"
    print("\n" + "=" * 80)
    print(f" SIGMA vs TPU — {title}")
    print("=" * 80)
    results = runner.run_all(sparsity_override=sparsity_override,
                             workload_names=selected_names)
    if not results:
        print(f"No workloads matched: {selected_names}")
        print(f"Available: {list_workloads()}")
        return []
    runner.print_report(results)

    avg_speedup   = sum(r.speedup() for r in results) / len(results)
    avg_sigma_eff = sum(r.sigma_metrics.overall_efficiency for r in results) / len(results)
    avg_tpu_eff   = sum(r.tpu_metrics.overall_efficiency for r in results) / len(results)
    print(f"\nAverage speedup         : {avg_speedup:.2f}x")
    print(f"Average SIGMA efficiency: {avg_sigma_eff:.1%}")
    print(f"Average TPU   efficiency: {avg_tpu_eff:.1%}")

    if breakdown:
        print_breakdown(results)

    if output:
        write_markdown_report(results, output, runner, breakdown=breakdown)

    return results


def run_custom(runner: BenchmarkRunner, M, K, N, sp_mk, sp_kn):
    print(f"\n{'='*60}")
    print(f" Custom GEMM ({M}, {K}, {N}) — sparsity MK={sp_mk:.0%}, KN={sp_kn:.0%}")
    print(f"{'='*60}")
    result = runner.profile_custom(M, K, N, sp_mk, sp_kn, label="custom")
    print(result.sigma_metrics.summary())
    print(f"\nTPU cycles   : {result.tpu_metrics.total_latency}")
    print(f"SIGMA cycles : {result.sigma_metrics.total_latency}")
    print(f"Speedup      : {result.speedup():.2f}x")
    return result


def run_sparsity_sweep(runner: BenchmarkRunner):
    print("\n" + "=" * 60)
    print(" Sparsity Sweep (GNMT 128×2048×4096)")
    print("=" * 60)
    shape = GEMMShape(128, 2048, 4096, "GNMT-128")
    sweep = runner.sparsity_sweep(shape, workload_name="GNMT")
    runner.print_sparsity_sweep(sweep)


def run_dataflow_comparison(runner: BenchmarkRunner, sp_mk, sp_kn):
    print("\n" + "=" * 60)
    print(" Dataflow Comparison (GNMT 128×2048×4096)")
    print("=" * 60)
    shape = GEMMShape(128, 2048, 4096, "GNMT-128")
    configs = runner.dataflow_comparison(shape, sp_mk, sp_kn)
    print(f"{'Dataflow':<20} {'Total cyc':>10} {'Stream cyc':>10} "
          f"{'Stat util':>10} {'Overall eff':>12}")
    print("-" * 65)
    for name, cfg in configs.items():
        print(f"{name:<20} {cfg.total_latency:>10} "
              f"{cfg.streaming_latency:>10} "
              f"{cfg.stat_utilization:>10.1%} "
              f"{cfg.overall_efficiency:>12.1%}")


def run_dse(runner: BenchmarkRunner):
    print("\n" + "=" * 60)
    print(" DPE Size Design-Space Exploration (GNMT 128×2048×4096)")
    print("=" * 60)
    shape = GEMMShape(128, 2048, 4096, "GNMT-128")
    results = runner.dpe_size_dse(shape, 0.3, 0.8,
                                  dpe_sizes=[8, 16, 32, 64, 128, 256])
    print(f"{'DPE size k':>12} {'Total cyc':>12} {'Stat util':>10} {'Overall eff':>12}")
    print("-" * 50)
    for k, m in sorted(results.items()):
        print(f"{k:>12} {m.total_latency:>12} "
              f"{m.stat_utilization:>10.1%} "
              f"{m.overall_efficiency:>12.1%}")


def main():
    args = parse_args()

    runner = BenchmarkRunner(
        dpe_size=args.dpe_size,
        max_dpes=args.max_dpes,
        bandwidth=args.bandwidth,
        tpu_size=args.tpu_size,
        seed=args.seed,
    )

    sp_mk = args.sparsity[0] if args.sparsity else 0.30
    sp_kn = args.sparsity[1] if args.sparsity else 0.80

    if args.custom:
        M, K, N = args.custom
        run_custom(runner, M, K, N, sp_mk, sp_kn)
    elif args.sweep:
        run_sparsity_sweep(runner)
    elif args.dataflow:
        run_dataflow_comparison(runner, sp_mk, sp_kn)
    elif args.dse:
        run_dse(runner)
    else:
        sp_override = (sp_mk, sp_kn) if args.sparsity else None
        run_all_workloads(
            runner,
            sparsity_override=sp_override,
            selected_names=args.workload,
            breakdown=args.breakdown,
            output=args.output,
        )


if __name__ == "__main__":
    main()
