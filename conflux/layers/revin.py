from typing import Tuple

import torch
import torch.nn as nn


class RevIN(nn.Module):
    """Parameter-free instance normalization over the temporal context window."""

    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps

    def normalize(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, L, C)
        Returns:
            x_norm: (B, L, C)
            mean: (B, 1, C)
            std: (B, 1, C)
        """
        mean = x.mean(dim=1, keepdim=True)
        std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
        return (x - mean) / std, mean, std

    def denormalize(self, y: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        """
        Args:
            y: (B, Q, H, C) or (B, H, C)
            mean: (B, 1, C)
            std: (B, 1, C)
        """
        if y.ndim == 4:
            return y * std.unsqueeze(1) + mean.unsqueeze(1)
        return y * std + mean
