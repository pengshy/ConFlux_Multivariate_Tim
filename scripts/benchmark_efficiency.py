"""
Diagnostic script for:
  1. Verifying Variate Sorting banded locality (Figure 6 & Appendix R)
  2. Benchmarking inference latency & peak memory across variable counts C in {32..1024} (Figure 5 & Appendix L)
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from conflux import ConFlux, ConFluxConfig
from conflux.data import generate_multivariate_series


def measure_banded_locality(assoc: torch.Tensor) -> float:
    """Compute weighted average positional distance sum_{i<j} A_ij * (i - j)^2 / sum_{i<j} A_ij."""
    c = assoc.shape[0]
    idx = torch.arange(c, device=assoc.device, dtype=assoc.dtype)
    dist_sq = (idx.unsqueeze(0) - idx.unsqueeze(1)) ** 2
    triu = torch.triu(torch.ones_like(assoc), diagonal=1)
    weights = assoc * triu
    return ((weights * dist_sq).sum() / weights.sum().clamp_min(1e-6)).item()


def save_sorting_heatmaps(before: torch.Tensor, after: torch.Tensor, output_path: str) -> Path:
    """Save the before/after association matrices required by Figure 6 / Appendix R."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    image = axes[0].imshow(before.cpu().numpy(), cmap="viridis")
    axes[0].set_title("Before Fiedler sorting")
    axes[1].imshow(after.cpu().numpy(), cmap="viridis")
    axes[1].set_title("After Fiedler sorting")
    for axis in axes:
        axis.set_xlabel("Variate index")
        axis.set_ylabel("Variate index")
    fig.colorbar(image, ax=axes.tolist(), shrink=0.8)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


@torch.no_grad()
def run_diagnostics(plot_path: str, skip_benchmark: bool, max_vars: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ConFlux diagnostics on {device}\n")

    # 1. Variate Sorting Locality Test
    series, _ = generate_multivariate_series(total_len=512, num_vars=48, num_groups=4, shuffle_channels=True)
    x = series.unsqueeze(0).to(device)
    cfg_small = ConFluxConfig.from_variant("mini", context_length=512, patch_size=8)
    model_sort = ConFlux(cfg_small).to(device).eval()

    _, perm, _, assoc = model_sort.sorter(x, return_assoc=True)
    assoc_before = assoc[0]
    p = perm[0]
    assoc_after = assoc_before[p][:, p]

    cost_before = measure_banded_locality(assoc_before)
    cost_after = measure_banded_locality(assoc_after)
    print(f"[Variate Sorting Locality] Weighted squared distance: before={cost_before:.2f} -> after={cost_after:.2f}")
    assert cost_after < cost_before, "Variate sorting should reduce weighted squared positional distance!"

    saved_plot = save_sorting_heatmaps(assoc_before, assoc_after, plot_path)
    print(f"[Variate Sorting Locality] Heatmaps saved to {saved_plot}")

    if skip_benchmark:
        print("Scalability benchmark skipped (--skip-benchmark).")
        return

    # 2. Inference Scalability Benchmark
    cfg = ConFluxConfig.from_variant("base", context_length=2048, patch_size=16)
    model = ConFlux(cfg).to(device).eval()
    print("\n[Scalability Benchmark] ConFlux-Base (L=2048, H=96, P=16)")
    print(f"{'Variables (C)':>14} | {'Patches (N)':>12} | {'Latency (ms)':>14} | {'Peak Mem (MB)':>14}")
    print("-" * 68)

    variable_counts = [c for c in (32, 64, 128, 256, 512, 1024) if c <= max_vars]
    for num_vars in variable_counts:
        inp = torch.randn(1, 2048, num_vars, device=device)
        # Use an identity permutation here: the C x C association calculation is
        # benchmarked separately, while this section measures encoder/decoder scaling.
        perm = torch.arange(num_vars, device=device).view(1, -1)
        inv_perm = perm

        # Warm up once, then report the median of three measured forwards.
        model(inp, pred_len=96, precomputed_perm=(perm, inv_perm))
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()

        latencies_ms = []
        for _ in range(3):
            t0 = time.perf_counter()
            output = model(inp, pred_len=96, precomputed_perm=(perm, inv_perm))
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            del output

        if device.type == "cuda":
            peak_mem = f"{torch.cuda.max_memory_allocated(device) / (1024 ** 2):.2f}"
        else:
            peak_mem = "N/A"
        elapsed_ms = statistics.median(latencies_ms)
        num_patches = (num_vars + cfg.patch_size - 1) // cfg.patch_size
        print(f"{num_vars:>14} | {num_patches:>12} | {elapsed_ms:>14.2f} | {peak_mem:>14}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ConFlux sorting and efficiency diagnostics")
    parser.add_argument("--plot-path", type=str, default="artifacts/sorting_locality.png")
    parser.add_argument("--skip-benchmark", action="store_true", help="Only run sorting diagnostics and save heatmaps")
    parser.add_argument("--max-vars", type=int, default=1024, help="Largest C for the scalability benchmark")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_diagnostics(args.plot_path, args.skip_benchmark, args.max_vars)
