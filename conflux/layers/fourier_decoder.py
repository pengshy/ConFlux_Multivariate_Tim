import math
from typing import Optional

import torch
import torch.nn as nn


class MultiQuantileFourierDecoder(nn.Module):
    """
    Multi-Quantile Fourier Basis Decoder (Section 4.3.2 & Section 4.4, Eq. 7, 8, 10).

    Projects variate representations Z_tilde in R^(B, C, d) into quantile latent
    tensors G in R^(B, |Q|, C, d), computes orthonormal rFFT along d, and synthesizes
    forecasts of arbitrary horizon H using learnable angular frequencies omega_k.
    """

    def __init__(
        self,
        d_model: int,
        num_quantiles: int,
        pred_length_base: int = 720,
        num_freq_bins: Optional[int] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_quantiles = num_quantiles
        max_bins = d_model // 2 + 1
        self.num_freq_bins = min(num_freq_bins or max_bins, max_bins)

        # Eq. (10): quantile-specific affine parameters W_q in R^(|Q| x d), b_q in R^(|Q|)
        self.W_q = nn.Parameter(torch.ones(num_quantiles, d_model))
        self.b_q = nn.Parameter(torch.zeros(num_quantiles))

        # Learnable spectral amplitude refinement
        self.real_scale = nn.Parameter(torch.ones(1, 1, 1, self.num_freq_bins))
        self.imag_scale = nn.Parameter(torch.ones(1, 1, 1, self.num_freq_bins))

        # Eq. (8): learnable discrete angular frequencies omega_k
        init_omega = (
            2.0 * math.pi * torch.arange(self.num_freq_bins, dtype=torch.float32) / float(pred_length_base)
        )
        self.omega = nn.Parameter(init_omega)

    def forward(self, z_tilde: torch.Tensor, pred_len: int) -> torch.Tensor:
        """
        Args:
            z_tilde: (B, C, d)
            pred_len: arbitrary forecast horizon H
        Returns:
            z_hat: (B, |Q|, C, H)
        """
        # 1. Quantile latent tensor G: (B, |Q|, C, d)
        g = (
            z_tilde.unsqueeze(1) * self.W_q.view(1, self.num_quantiles, 1, self.d_model)
            + self.b_q.view(1, self.num_quantiles, 1, 1)
        )

        # 2. Orthonormal DFT along feature dimension d (in float32 for numerical stability)
        with torch.amp.autocast(device_type=z_tilde.device.type, enabled=False):
            f_complex = torch.fft.rfft(g.float(), dim=-1, norm="ortho")[..., : self.num_freq_bins]
            re_f = f_complex.real * self.real_scale
            im_f = f_complex.imag * self.imag_scale

            # 3. Synthesize arbitrary horizon t = 1..H via sinusoidal bases
            t = torch.arange(1, pred_len + 1, device=z_tilde.device, dtype=torch.float32)
            phase = self.omega.unsqueeze(1) * t.unsqueeze(0)  # (K, H)
            cos_basis = torch.cos(phase)
            sin_basis = torch.sin(phase)

            scale = 1.0 / math.sqrt(self.num_freq_bins)
            z_hat = scale * (torch.matmul(re_f, cos_basis) + torch.matmul(im_f, sin_basis))

        return z_hat.to(z_tilde.dtype)
