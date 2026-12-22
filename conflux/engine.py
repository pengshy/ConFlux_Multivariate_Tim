from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from conflux.losses import MultiQuantileLoss, compute_forecast_metrics
from conflux.model import ConFlux


def train_one_epoch(
    model: ConFlux,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: MultiQuantileLoss,
    device: torch.device,
    pred_len: int,
    grad_clip: float = 1.0,
    use_amp: bool = False,
    precomputed_perm: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> float:
    model.train()
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp and device.type == "cuda")
    total_loss = 0.0
    num_batches = 0

    for x, y in dataloader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            out = model(
                x,
                pred_len=pred_len,
                precomputed_perm=precomputed_perm,
                return_normalized=True,
            )
            # Normalize target with the exact same RevIN statistics (Section 4.4)
            y_norm = (y - out["mean"]) / out["std"]
            loss = criterion(out["quantiles_norm"], y_norm)

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(1, num_batches)


@torch.no_grad()
def evaluate(
    model: ConFlux,
    dataloader: DataLoader,
    criterion: MultiQuantileLoss,
    device: torch.device,
    pred_len: int,
    precomputed_perm: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    total_mae = 0.0
    total_samples = 0

    for x, y in dataloader:
        bsz = x.shape[0]
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        out = model(
            x,
            pred_len=pred_len,
            precomputed_perm=precomputed_perm,
            return_normalized=True,
        )
        y_norm = (y - out["mean"]) / out["std"]
        loss = criterion(out["quantiles_norm"], y_norm).item()
        metrics = compute_forecast_metrics(out["point_pred"], y)

        total_loss += loss * bsz
        total_mse += metrics["mse"] * bsz
        total_mae += metrics["mae"] * bsz
        total_samples += bsz

    denom = max(1, total_samples)
    return {
        "loss": total_loss / denom,
        "mse": total_mse / denom,
        "mae": total_mae / denom,
    }


def save_checkpoint(model: ConFlux, path: str, extra: Optional[dict] = None) -> None:
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": model.config.__dict__,
        "model_state_dict": model.state_dict(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, ckpt_path)
