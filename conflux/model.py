import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from conflux.config import ConFluxConfig
from conflux.layers import (
    MultiQuantileFourierDecoder,
    RevIN,
    VariatePatchingEncoder,
    VariateSorter,
)


class ConFlux(nn.Module):
    """
    ConFlux: Multivariate Time Series in Flux, One Unified Forecast in Confluence.

    Supports arbitrary variable count C, arbitrary lookback length L_in (via Fourier
    basis resampling when L_in != config.context_length), and arbitrary forecast
    horizon H (via Fourier Basis Decoder).
    """

    def __init__(self, config: ConFluxConfig):
        super().__init__()
        self.config = config
        self.revin = RevIN()
        self.sorter = VariateSorter(
            mi_bins=config.mi_bins,
            trend_kernel=config.trend_kernel,
            anomaly_z_thresh=config.anomaly_z_thresh,
            weights=config.association_weights,
        )

        # Section 4.2: Shared Variate Embedding W_e in R^(d x L)
        self.variate_embedding = nn.Linear(config.context_length, config.d_model)

        # Section 4.3.1: Variate Patching Transformer Encoder
        self.encoder = VariatePatchingEncoder(
            num_layers=config.num_layers,
            d_model=config.d_model,
            num_heads=config.num_heads,
            d_ff=config.d_ff,
            patch_size=config.patch_size,
            dropout=config.dropout,
        )

        # Section 4.3.2 & 4.4: Multi-Quantile Fourier Basis Decoder
        self.decoder = MultiQuantileFourierDecoder(
            d_model=config.d_model,
            num_quantiles=len(config.quantiles),
            pred_length_base=config.pred_length_base,
            num_freq_bins=config.num_freq_bins,
        )

        if 0.50 in config.quantiles:
            self.median_idx = config.quantiles.index(0.50)
        else:
            self.median_idx = len(config.quantiles) // 2

    def _align_lookback_fourier(self, x: torch.Tensor) -> torch.Tensor:
        """Appendix K: Resample L_in to context_length while preserving signal scale."""
        _, seq_len, _ = x.shape
        target_len = self.config.context_length
        if seq_len == target_len:
            return x
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            spec = torch.fft.rfft(x.float(), dim=1, norm="ortho")
            x_resampled = torch.fft.irfft(spec, n=target_len, dim=1, norm="ortho")
            # Orthonormal FFTs scale a constant component by sqrt(L_in / L_target).
            # Compensate so resampling changes resolution, not the series amplitude.
            x_resampled = x_resampled * math.sqrt(target_len / seq_len)
        return x_resampled.to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        pred_len: int,
        enable_sorting: Optional[bool] = None,
        enable_patching: Optional[bool] = None,
        precomputed_perm: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_normalized: bool = False,
        return_assoc: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: (B, L_in, C)
            pred_len: target prediction horizon H
            enable_sorting: override config.enable_sorting
            enable_patching: override config.enable_patching_train / enable_patching_infer
            precomputed_perm: optional (perm, inv_perm) each of shape (B, C) or (1, C)
            return_normalized: include normalized quantile predictions for loss calculation
            return_assoc: include association matrix A for visualization/diagnostics
        """
        bsz, _, num_vars = x.shape

        use_sorting = self.config.enable_sorting if enable_sorting is None else enable_sorting
        if enable_patching is None:
            use_patching = (
                self.config.enable_patching_train if self.training else self.config.enable_patching_infer
            )
        else:
            use_patching = enable_patching

        # 1. RevIN Normalization
        x_norm, mean, std = self.revin.normalize(x)

        # 2. Align lookback length via Fourier resampling if needed
        x_aligned = self._align_lookback_fourier(x_norm)

        # 3. Variate Sorting
        assoc = None
        if precomputed_perm is not None:
            perm, inv_perm = precomputed_perm
            if perm.shape[0] == 1 and bsz > 1:
                perm = perm.expand(bsz, -1)
                inv_perm = inv_perm.expand(bsz, -1)
            idx = perm.unsqueeze(1).expand(bsz, x_aligned.shape[1], num_vars)
            x_sorted = torch.gather(x_aligned, dim=2, index=idx)
        elif use_sorting:
            x_sorted, perm, inv_perm, assoc = self.sorter(x_aligned, return_assoc=return_assoc)
        else:
            perm = torch.arange(num_vars, device=x.device).unsqueeze(0).expand(bsz, num_vars)
            inv_perm = perm
            x_sorted = x_aligned

        # 4. Variate Embedding: (B, L, C) -> (B, C, d)
        z = self.variate_embedding(x_sorted.transpose(1, 2))

        # 5. Variate Patching Transformer Encoder: (B, C, d)
        z_tilde = self.encoder(z, enable_patching=use_patching)

        # 6. Multi-Quantile Fourier Basis Decoder: (B, |Q|, C, H)
        z_hat_sorted = self.decoder(z_tilde, pred_len=pred_len)

        # 7. Restore original channel order via inverse permutation: (B, |Q|, H, C)
        num_q = z_hat_sorted.shape[1]
        inv_idx = inv_perm.view(bsz, 1, num_vars, 1).expand(bsz, num_q, num_vars, pred_len)
        z_hat_unsorted = torch.gather(z_hat_sorted, dim=2, index=inv_idx).transpose(2, 3)

        # 8. RevIN Denormalization
        y_hat = self.revin.denormalize(z_hat_unsorted, mean, std)
        point_pred = y_hat[:, self.median_idx, :, :]

        outputs: Dict[str, torch.Tensor] = {
            "quantiles_pred": y_hat,
            "point_pred": point_pred,
            "mean": mean,
            "std": std,
            "perm": perm,
            "inv_perm": inv_perm,
        }
        if return_normalized:
            outputs["quantiles_norm"] = z_hat_unsorted
        if return_assoc and assoc is not None:
            outputs["assoc"] = assoc
        return outputs
