"""
Synthetic multivariate time series generator inspired by KernelSynth (Chronos)
extended with structured cross-variable group dependencies (Section 5.1).

Generates coupled latent basis signals (periodic, linear trend, RBF/smooth, spikes)
and mixes them into correlated variate groups with random channel permutations,
making it ideal for both pre-training augmentation and verifying Variate Sorting.
"""

import math
from typing import Tuple

import torch
from torch.utils.data import Dataset


def generate_multivariate_series(
    total_len: int,
    num_vars: int,
    num_groups: int = 4,
    noise_std: float = 0.08,
    anomaly_prob: float = 0.01,
    shuffle_channels: bool = True,
    generator: torch.Generator = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate a synthetic multivariate series X of shape (total_len, num_vars)
    with block-structured cross-variable dependencies.

    Returns:
        series: (total_len, num_vars) float32 tensor
        group_ids: (num_vars,) int64 tensor indicating ground-truth group membership
    """
    t = torch.linspace(0.0, 1.0, total_len)
    eff_groups = max(1, min(num_groups, num_vars))

    # Build latent group factors combining periodic + trend + smooth + co-occurring anomalies
    group_signals = []
    for g in range(eff_groups):
        freq1 = 4.0 + 3.0 * g + float(torch.rand(1, generator=generator).item()) * 2.0
        freq2 = freq1 * (2.0 + float(torch.rand(1, generator=generator).item()))
        phase1 = float(torch.rand(1, generator=generator).item()) * 2.0 * math.pi
        phase2 = float(torch.rand(1, generator=generator).item()) * 2.0 * math.pi
        slope = (float(torch.rand(1, generator=generator).item()) - 0.5) * 1.5

        seasonal = torch.sin(2.0 * math.pi * freq1 * t + phase1) + 0.4 * torch.cos(
            2.0 * math.pi * freq2 * t + phase2
        )
        trend = slope * (t - 0.5)
        anomaly_mask = (torch.rand(total_len, generator=generator) < anomaly_prob).float()
        anomaly_amp = (torch.randn(total_len, generator=generator) * 3.0) * anomaly_mask
        group_signals.append(seasonal + trend + anomaly_amp)

    group_mat = torch.stack(group_signals, dim=1)  # (total_len, eff_groups)

    # Assign each variable to a group with slight amplitude/phase shift & idiosyncratic noise
    group_ids = torch.arange(num_vars) % eff_groups
    series = torch.zeros(total_len, num_vars, dtype=torch.float32)
    for c in range(num_vars):
        g = int(group_ids[c].item())
        scale = 0.7 + 0.6 * float(torch.rand(1, generator=generator).item())
        bias = (float(torch.rand(1, generator=generator).item()) - 0.5) * 0.5
        noise = torch.randn(total_len, generator=generator) * noise_std
        series[:, c] = scale * group_mat[:, g] + bias + noise

    if shuffle_channels:
        perm = torch.randperm(num_vars, generator=generator)
        series = series[:, perm]
        group_ids = group_ids[perm]

    return series, group_ids


class MultivariateKernelSynthDataset(Dataset):
    """On-the-fly synthetic multivariate dataset for smoke testing or pre-training augmentation."""

    def __init__(
        self,
        num_samples: int,
        context_len: int,
        pred_len: int,
        num_vars: int,
        num_groups: int = 4,
        seed: int = 42,
    ):
        super().__init__()
        self.num_samples = num_samples
        self.context_len = context_len
        self.pred_len = pred_len
        self.num_vars = num_vars
        self.num_groups = num_groups
        self.seed = seed

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator()
        gen.manual_seed(self.seed + idx)
        series, _ = generate_multivariate_series(
            total_len=self.context_len + self.pred_len,
            num_vars=self.num_vars,
            num_groups=self.num_groups,
            generator=gen,
        )
        x = series[: self.context_len]
        y = series[self.context_len : self.context_len + self.pred_len]
        return x, y
