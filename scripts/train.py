"""
CLI entrypoint for training, fine-tuning, zero-shot evaluation, and ablation studies of ConFlux.

Examples:
  # 1. Quick synthetic smoke run (no external dataset needed)
  python scripts/train.py --mode synthetic --variant mini --epochs 2 --context-len 128 --pred-len 48 --num-vars 32

  # 2. From-scratch training on a CSV/NPZ dataset (e.g. ETTh1.csv)
  python scripts/train.py --mode train --data-path data/ETTh1.csv --variant base --context-len 512 --pred-len 96

  # 3. Zero-shot evaluation from a pretrained checkpoint
  python scripts/train.py --mode eval --checkpoint checkpoints/conflux_base.pt --data-path data/ETTh1.csv --pred-len 192

  # 4. Ablation study (Table 3): --no-sort | --no-patch-train | --no-patch-infer
  python scripts/train.py --mode synthetic --variant mini --no-sort
"""

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from conflux import ConFlux, ConFluxConfig, MultiQuantileLoss
from conflux.data import MultivariateKernelSynthDataset, create_dataloaders
from conflux.engine import evaluate, save_checkpoint, train_one_epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ConFlux Training & Evaluation CLI")
    parser.add_argument("--mode", type=str, default="synthetic", choices=["synthetic", "train", "eval"])
    parser.add_argument("--variant", type=str, default="base", choices=["mini", "small", "base", "large"])
    parser.add_argument("--data-path", type=str, default=None, help="Path to .csv / .npy / .npz dataset")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path for fine-tuning or zero-shot eval")
    parser.add_argument("--save-path", type=str, default="checkpoints/conflux_best.pt")

    # Architecture & sequence settings
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--context-len", type=int, default=2048, help="Model training context length L")
    parser.add_argument("--input-len", type=int, default=None, help="Actual input window length (tests Fourier resampling if != context-len)")
    parser.add_argument("--pred-len", type=int, default=96)
    parser.add_argument("--pred-len-base", type=int, default=720)
    parser.add_argument("--num-vars", type=int, default=32, help="Number of variables for synthetic mode")
    parser.add_argument("--target-num-vars", type=int, default=None, help="Optional variable count alignment (e.g. 1000 for pretraining)")

    # Training settings (Appendix G defaults: lr=1e-3, batch_size=32, epochs=3)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true", help="Enable CUDA automatic mixed precision")
    parser.add_argument("--seed", type=int, default=42)

    # Ablation switches (Table 3)
    parser.add_argument("--no-sort", action="store_true", help="w/o Sort: disable Variate Sorting")
    parser.add_argument("--no-patch-train", action="store_true", help="w/o PiT: disable Variate Patching during training")
    parser.add_argument("--no-patch-infer", action="store_true", help="w/o PiI: disable Variate Patching during inference")

    return parser.parse_args()


def resolve_variant(config: ConFluxConfig) -> str:
    """Infer the preset name from architecture dimensions stored in a checkpoint."""
    for variant in ("mini", "small", "base", "large"):
        preset = ConFluxConfig.from_variant(variant)
        if (
            config.num_layers,
            config.num_heads,
            config.d_model,
            config.d_ff,
        ) == (
            preset.num_layers,
            preset.num_heads,
            preset.d_model,
            preset.d_ff,
        ):
            return variant
    return "custom"


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_len = args.input_len or args.context_len

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg_dict = ckpt["config"]
        cfg_dict["enable_sorting"] = not args.no_sort
        cfg_dict["enable_patching_train"] = not args.no_patch_train
        cfg_dict["enable_patching_infer"] = not args.no_patch_infer
        config = ConFluxConfig(**cfg_dict)
        model = ConFlux(config).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded checkpoint from {args.checkpoint}")
    else:
        config = ConFluxConfig.from_variant(
            args.variant,
            patch_size=args.patch_size,
            context_length=args.context_len,
            pred_length_base=args.pred_len_base,
            enable_sorting=not args.no_sort,
            enable_patching_train=not args.no_patch_train,
            enable_patching_infer=not args.no_patch_infer,
        )
        model = ConFlux(config).to(device)

    model_variant = resolve_variant(config)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Device: {device} | Model: ConFlux-{model_variant} | Params: {num_params / 1e6:.2f}M")

    if args.mode == "synthetic":
        train_ds = MultivariateKernelSynthDataset(64, input_len, args.pred_len, args.num_vars, seed=args.seed)
        val_ds = MultivariateKernelSynthDataset(16, input_len, args.pred_len, args.num_vars, seed=args.seed + 1000)
        test_ds = MultivariateKernelSynthDataset(16, input_len, args.pred_len, args.num_vars, seed=args.seed + 2000)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    else:
        if not args.data_path:
            raise ValueError("--data-path is required when --mode is 'train' or 'eval'.")
        train_loader, val_loader, test_loader = create_dataloaders(
            data_path=args.data_path,
            context_len=input_len,
            pred_len=args.pred_len,
            batch_size=args.batch_size,
            target_num_vars=args.target_num_vars,
        )

    criterion = MultiQuantileLoss(config.quantiles).to(device)

    if args.mode == "eval":
        metrics = evaluate(model, test_loader, criterion, device, pred_len=args.pred_len)
        print(f"[Zero-Shot / Eval] Loss={metrics['loss']:.4f} | MSE={metrics['mse']:.4f} | MAE={metrics['mae']:.4f}")
        return

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_val_mse = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            pred_len=args.pred_len,
            grad_clip=args.grad_clip,
            use_amp=args.amp,
        )
        val_metrics = evaluate(model, val_loader, criterion, device, pred_len=args.pred_len)
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss={train_loss:.4f} | "
            f"Val Loss={val_metrics['loss']:.4f} | "
            f"Val MSE={val_metrics['mse']:.4f} | Val MAE={val_metrics['mae']:.4f}"
        )
        if val_metrics["mse"] < best_val_mse:
            best_val_mse = val_metrics["mse"]
            save_checkpoint(
                model,
                args.save_path,
                extra={"variant": model_variant, "epoch": epoch, "val_metrics": val_metrics},
            )

    test_metrics = evaluate(model, test_loader, criterion, device, pred_len=args.pred_len)
    print(f"[Test] Loss={test_metrics['loss']:.4f} | MSE={test_metrics['mse']:.4f} | MAE={test_metrics['mae']:.4f}")


if __name__ == "__main__":
    main()
