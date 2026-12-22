from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiQuantileLoss(nn.Module):
    """Multi-quantile pinball loss (Section 4.4, Eq. 9)."""

    def __init__(self, quantiles: Tuple[float, ...]):
        super().__init__()
        q_tensor = torch.tensor(quantiles, dtype=torch.float32).view(1, len(quantiles), 1, 1)
        self.register_buffer("q", q_tensor)

    def forward(self, pred_quantiles: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_quantiles: (B, |Q|, H, C) normalized quantile forecasts
            target: (B, H, C) normalized ground truth
        """
        target_exp = target.unsqueeze(1)
        err = target_exp - pred_quantiles
        loss = torch.maximum(self.q * err, (self.q - 1.0) * err)
        return loss.sum(dim=1).mean()


@torch.no_grad()
def compute_forecast_metrics(pred: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    """Compute standard MSE and MAE forecasting metrics (Appendix F)."""
    mse = F.mse_loss(pred, target).item()
    mae = F.l1_loss(pred, target).item()
    return {"mse": mse, "mae": mae}
