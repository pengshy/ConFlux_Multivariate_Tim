"""
Standard multivariate time series dataset loader for CSV (ETT, Weather, Solar, ECL)
and NPZ (PEMS03/04/07/08) benchmarks with train/val/test chronological splitting
and training-set standardization.
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _load_raw_array(data_path: str) -> np.ndarray:
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {data_path}")

    suffix = path.suffix.lower()
    if suffix == ".npz":
        npz = np.load(path)
        key = "data" if "data" in npz else list(npz.keys())[0]
        arr = npz[key]
        # PEMS datasets often have shape (T, N, F); take primary traffic flow channel (0)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        return arr.astype(np.float32)
    elif suffix == ".npy":
        arr = np.load(path)
        if arr.ndim == 3:
            arr = arr[:, :, 0]
        return arr.astype(np.float32)
    elif suffix == ".csv":
        # Lightweight CSV parser without requiring pandas
        with path.open("r", encoding="utf-8") as f:
            header = f.readline().strip().split(",")
            first_row = f.readline().strip().split(",")
        # Detect if first column is a non-numeric timestamp (e.g. 'date')
        start_col = 0
        try:
            float(first_row[0])
        except ValueError:
            start_col = 1
        arr = np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(start_col, len(header)), dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        return arr
    else:
        raise ValueError(f"Unsupported dataset extension '{suffix}'. Expected .csv, .npy, or .npz.")


class MultivariateTimeSeriesDataset(Dataset):
    """
    Sliding-window dataset following standard long-term / short-term forecasting splits
    (default 70% train / 10% val / 20% test, standardized using train-split statistics).
    """

    def __init__(
        self,
        data: np.ndarray,
        split: str,
        context_len: int,
        pred_len: int,
        split_ratios: Tuple[float, float, float] = (0.7, 0.1, 0.2),
        scale: bool = True,
        target_num_vars: Optional[int] = None,
    ):
        super().__init__()
        assert split in ("train", "val", "test"), f"Invalid split: {split}"
        self.context_len = context_len
        self.pred_len = pred_len
        self.target_num_vars = target_num_vars

        total_len = len(data)
        num_train = int(total_len * split_ratios[0])
        num_test = int(total_len * split_ratios[2])
        num_val = total_len - num_train - num_test

        borders = {
            "train": (0, num_train),
            "val": (max(0, num_train - context_len), num_train + num_val),
            "test": (max(0, total_len - num_test - context_len), total_len),
        }
        start, end = borders[split]

        if scale:
            train_data = data[:num_train]
            self.mean = train_data.mean(axis=0, keepdims=True)
            self.std = train_data.std(axis=0, keepdims=True) + 1e-6
            scaled = (data - self.mean) / self.std
        else:
            self.mean = np.zeros((1, data.shape[1]), dtype=np.float32)
            self.std = np.ones((1, data.shape[1]), dtype=np.float32)
            scaled = data

        self.series = torch.from_numpy(scaled[start:end].astype(np.float32))
        self.num_windows = max(0, len(self.series) - context_len - pred_len + 1)
        if self.num_windows == 0:
            raise ValueError(
                f"Split '{split}' length ({len(self.series)}) is smaller than "
                f"context_len + pred_len ({context_len + pred_len})."
            )

    def _align_num_vars(self, tensor: torch.Tensor) -> torch.Tensor:
        """Optional variable-count unification (Appendix G: e.g., C=1000 during multi-dataset pre-training)."""
        if self.target_num_vars is None:
            return tensor
        cur_c = tensor.shape[-1]
        tgt_c = self.target_num_vars
        if cur_c == tgt_c:
            return tensor
        elif cur_c > tgt_c:
            return tensor[:, :tgt_c]
        else:
            reps = (tgt_c + cur_c - 1) // cur_c
            return tensor.repeat(1, reps)[:, :tgt_c]

    def __len__(self) -> int:
        return self.num_windows

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.series[idx : idx + self.context_len]
        y = self.series[idx + self.context_len : idx + self.context_len + self.pred_len]
        return self._align_num_vars(x), self._align_num_vars(y)


def create_dataloaders(
    data_path: str,
    context_len: int,
    pred_len: int,
    batch_size: int = 32,
    num_workers: int = 0,
    split_ratios: Tuple[float, float, float] = (0.7, 0.1, 0.2),
    scale: bool = True,
    target_num_vars: Optional[int] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    raw = _load_raw_array(data_path)
    train_ds = MultivariateTimeSeriesDataset(
        raw, "train", context_len, pred_len, split_ratios, scale, target_num_vars
    )
    val_ds = MultivariateTimeSeriesDataset(
        raw, "val", context_len, pred_len, split_ratios, scale, target_num_vars
    )
    test_ds = MultivariateTimeSeriesDataset(
        raw, "test", context_len, pred_len, split_ratios, scale, target_num_vars
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader
