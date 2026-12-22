from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class VariateSorter(nn.Module):
    """
    Variate Sorting module (Section 4.1, Appendix A & Appendix B).

    Computes five complementary pairwise association matrices:
      1. Linear correlation (Pearson)
      2. Non-linear dependence (discretized Mutual Information via vectorized one-hot matmul)
      3. Trend similarity (moving-average trend + Pearson)
      4. Periodic similarity (dominant rFFT period + Gaussian kernel)
      5. Anomaly co-occurrence (z-score extreme overlap ratio)

    Normalizes each matrix to [0, 1], aggregates them into a weighted graph adjacency A,
    extracts the Fiedler vector (2nd smallest eigenvector of L = D - A), and sorts variates.
    """

    def __init__(
        self,
        mi_bins: int = 16,
        trend_kernel: int = 25,
        anomaly_z_thresh: float = 2.5,
        weights: Tuple[float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0),
        eps: float = 1e-6,
    ):
        super().__init__()
        self.mi_bins = mi_bins
        self.trend_kernel = trend_kernel
        self.anomaly_z_thresh = anomaly_z_thresh
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))
        self.eps = eps

    def _minmax_norm(self, mat: torch.Tensor) -> torch.Tensor:
        mat = torch.nan_to_num(mat, nan=0.0, posinf=1.0, neginf=0.0)
        bsz = mat.shape[0]
        flat = mat.view(bsz, -1)
        m_min = flat.min(dim=-1)[0].view(bsz, 1, 1)
        m_max = flat.max(dim=-1)[0].view(bsz, 1, 1)
        denom = (m_max - m_min).clamp_min(self.eps)
        return ((mat - m_min) / denom).clamp(0.0, 1.0)

    def _pearson_corr(self, x: torch.Tensor) -> torch.Tensor:
        xm = x - x.mean(dim=1, keepdim=True)
        norm = torch.sqrt((xm ** 2).sum(dim=1, keepdim=True) + self.eps)
        xn = xm / norm
        corr = torch.bmm(xn.transpose(1, 2), xn)
        return corr.abs().clamp(0.0, 1.0)

    def _mutual_info(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, num_vars = x.shape
        bins_m = self.mi_bins
        x_min = x.min(dim=1, keepdim=True)[0]
        x_max = x.max(dim=1, keepdim=True)[0]
        scaled = (x - x_min) / (x_max - x_min + self.eps)
        bins = (scaled * (bins_m - 1)).long().clamp(0, bins_m - 1)

        oh = F.one_hot(bins, num_classes=bins_m).to(x.dtype)  # (B, L, C, M)
        oh_flat = oh.view(bsz, seq_len, num_vars * bins_m)

        # Single batched matmul computes all C x C joint distributions
        p_joint = torch.bmm(oh_flat.transpose(1, 2), oh_flat) / float(seq_len)
        p_joint = p_joint.view(bsz, num_vars, bins_m, num_vars, bins_m).permute(0, 1, 3, 2, 4)

        p_marg = oh.mean(dim=1)  # (B, C, M)
        p_prod = p_marg.unsqueeze(2).unsqueeze(4) * p_marg.unsqueeze(1).unsqueeze(3)

        ratio = (p_joint + self.eps) / (p_prod + self.eps)
        mi = (p_joint * torch.log(ratio.clamp_min(self.eps))).sum(dim=(-1, -2))
        return mi.clamp_min(0.0)

    def _trend_similarity(self, x: torch.Tensor) -> torch.Tensor:
        w = min(self.trend_kernel, x.shape[1])
        xt = x.transpose(1, 2)
        xt_pad = F.pad(xt, (w - 1, 0), mode="replicate")
        trend = F.avg_pool1d(xt_pad, kernel_size=w, stride=1).transpose(1, 2)
        return self._pearson_corr(trend)

    def _periodic_similarity(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, num_vars = x.shape
        xm = x - x.mean(dim=1, keepdim=True)
        spec = torch.fft.rfft(xm, dim=1).abs()
        if spec.shape[1] <= 1:
            return torch.ones(bsz, num_vars, num_vars, device=x.device, dtype=x.dtype)
        dom_idx = spec[:, 1:, :].argmax(dim=1) + 1
        periods = float(seq_len) / dom_idx.to(x.dtype)
        sigma_p = periods.std(dim=1, unbiased=False).view(bsz, 1, 1) + self.eps
        diff_sq = (periods.unsqueeze(2) - periods.unsqueeze(1)) ** 2
        return torch.exp(-diff_sq / (2.0 * sigma_p ** 2))

    def _anomaly_cooccurrence(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True, unbiased=False) + self.eps
        z = (x - mean) / std
        a = (z.abs() > self.anomaly_z_thresh).to(x.dtype)
        inter = torch.bmm(a.transpose(1, 2), a)
        counts = a.sum(dim=1)
        denom = counts.unsqueeze(2) + counts.unsqueeze(1) + self.eps
        return inter / denom

    @torch.no_grad()
    def compute_association_matrix(self, x: torch.Tensor) -> torch.Tensor:
        """Compute normalized aggregated association matrix A in [0, 1]^(B, C, C)."""
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            a1 = self._minmax_norm(self._pearson_corr(xf))
            a2 = self._minmax_norm(self._mutual_info(xf))
            a3 = self._minmax_norm(self._trend_similarity(xf))
            a4 = self._minmax_norm(self._periodic_similarity(xf))
            a5 = self._minmax_norm(self._anomaly_cooccurrence(xf))

            w = self.weights / self.weights.sum()
            assoc = w[0] * a1 + w[1] * a2 + w[2] * a3 + w[3] * a4 + w[4] * a5
            assoc = 0.5 * (assoc + assoc.transpose(1, 2))
            return assoc.clamp(0.0, 1.0)

    @torch.no_grad()
    def compute_permutation(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute Fiedler-vector permutation indices.
        Returns:
            perm: (B, C)
            inv_perm: (B, C)
            assoc: (B, C, C)
        """
        bsz, _, num_vars = x.shape
        if num_vars <= 2:
            perm = torch.arange(num_vars, device=x.device).unsqueeze(0).expand(bsz, num_vars)
            assoc = self.compute_association_matrix(x)
            return perm, perm, assoc

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            assoc = self.compute_association_matrix(x)
            # Add tiny uniform connectivity floor to avoid degenerate lambda_2 = 0 on disconnected graphs
            adj = assoc + 1e-6
            eye = torch.eye(num_vars, device=x.device, dtype=torch.float32).unsqueeze(0)
            adj = adj * (1.0 - eye)

            deg = adj.sum(dim=-1)
            lap = torch.diag_embed(deg) - adj

            _, eigvecs = torch.linalg.eigh(lap)
            fiedler = eigvecs[:, :, 1]

            # Fix global sign ambiguity of eigenvector u_2 deterministically
            max_idx = fiedler.abs().argmax(dim=-1, keepdim=True)
            signs = torch.sign(fiedler.gather(1, max_idx))
            signs = torch.where(signs == 0, torch.ones_like(signs), signs)
            fiedler = fiedler * signs

            perm = torch.argsort(fiedler, dim=-1)
            inv_perm = torch.argsort(perm, dim=-1)

        return perm, inv_perm, assoc

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        return_assoc: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: (B, L, C)
        Returns:
            x_sorted: (B, L, C)
            perm: (B, C)
            inv_perm: (B, C)
            assoc: (B, C, C) if return_assoc else None
        """
        bsz, seq_len, num_vars = x.shape
        perm, inv_perm, assoc = self.compute_permutation(x)
        idx = perm.unsqueeze(1).expand(bsz, seq_len, num_vars)
        x_sorted = torch.gather(x, dim=2, index=idx)
        return x_sorted, perm, inv_perm, (assoc if return_assoc else None)
