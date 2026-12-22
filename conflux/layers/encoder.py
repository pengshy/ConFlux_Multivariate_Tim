import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class VariatePatchingEncoderLayer(nn.Module):
    """
    Single Variate Patching Transformer Encoder Layer (Section 4.3.1 & Figure 3b).

    Flow:
      1. Variate Patching (masked mean pooling over groups of P adjacent sorted variates)
      2. Pre-LayerNorm + Multi-Head Self-Attention over N = ceil(C / P) patch tokens
      3. Variate Unpatching (repeat_interleave copy back to C variates) + Residual connection
      4. Pre-LayerNorm + Feed-Forward Network + Residual connection at variate granularity
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        patch_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def _variate_patch(self, z: torch.Tensor) -> Tuple[torch.Tensor, int]:
        bsz, num_vars, d_model = z.shape
        p = min(self.patch_size, num_vars)
        num_patches = math.ceil(num_vars / p)
        pad_len = num_patches * p - num_vars

        if pad_len > 0:
            z_pad = F.pad(z, (0, 0, 0, pad_len), value=0.0)
            mask = torch.ones((1, num_vars, 1), device=z.device, dtype=z.dtype)
            mask_pad = F.pad(mask, (0, 0, 0, pad_len), value=0.0)

            z_reshaped = z_pad.view(bsz, num_patches, p, d_model)
            mask_reshaped = mask_pad.view(1, num_patches, p, 1)
            z_patch = z_reshaped.sum(dim=2) / mask_reshaped.sum(dim=2).clamp_min(1.0)
        else:
            z_patch = z.view(bsz, num_patches, p, d_model).mean(dim=2)

        return z_patch, p

    @staticmethod
    def _variate_unpatch(z_patch: torch.Tensor, patch_size: int, num_vars: int) -> torch.Tensor:
        return z_patch.repeat_interleave(patch_size, dim=1)[:, :num_vars, :]

    def forward(self, z: torch.Tensor, enable_patching: bool = True) -> torch.Tensor:
        _, num_vars, _ = z.shape
        if enable_patching and self.patch_size > 1:
            z_patch, eff_p = self._variate_patch(z)
            u = self.norm1(z_patch)
            attn_out, _ = self.attn(u, u, u, need_weights=False)
            delta = self._variate_unpatch(self.dropout1(attn_out), eff_p, num_vars)
        else:
            u = self.norm1(z)
            attn_out, _ = self.attn(u, u, u, need_weights=False)
            delta = self.dropout1(attn_out)

        z = z + delta
        z = z + self.ffn(self.norm2(z))
        return z


class VariatePatchingEncoder(nn.Module):
    """Stack of VariatePatchingEncoderLayer blocks with final LayerNorm."""

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        patch_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            VariatePatchingEncoderLayer(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                patch_size=patch_size,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, z: torch.Tensor, enable_patching: bool = True) -> torch.Tensor:
        for layer in self.layers:
            z = layer(z, enable_patching=enable_patching)
        return self.final_norm(z)
