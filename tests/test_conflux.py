import unittest

import torch

from conflux import ConFlux, ConFluxConfig, MultiQuantileLoss, compute_forecast_metrics
from conflux.data import generate_multivariate_series


class TestConFlux(unittest.TestCase):
    def test_parameter_counts_match_architecture(self):
        """Verify all presets against the parameter counts implied by Table 5 dimensions."""
        expected_ranges = {
            "mini": (2.0, 2.2),
            "small": (6.4, 6.6),
            "base": (29.3, 29.5),
            "large": (86.5, 86.8),
        }
        for variant, (lower, upper) in expected_ranges.items():
            model = ConFlux(ConFluxConfig.from_variant(variant))
            num_params_m = sum(p.numel() for p in model.parameters()) / 1e6
            self.assertGreater(num_params_m, lower, msg=variant)
            self.assertLess(num_params_m, upper, msg=variant)

    def test_variate_sorting_improves_locality_and_is_invertible(self):
        """Fiedler sorting must lower quadratic Laplacian energy and have exact inverse permutation."""
        series, _ = generate_multivariate_series(
            total_len=256, num_vars=24, num_groups=4, shuffle_channels=True
        )
        x = series.unsqueeze(0)
        model = ConFlux(ConFluxConfig.from_variant("mini", context_length=256, patch_size=4))
        x_sorted, perm, inv_perm, assoc = model.sorter(x, return_assoc=True)

        # Exact invertibility
        restored = torch.gather(x_sorted, dim=2, index=inv_perm.unsqueeze(1).expand_as(x_sorted))
        self.assertTrue(torch.allclose(x, restored, atol=1e-6))

        # Weighted squared positional distance strictly decreases
        a = assoc[0]
        idx = torch.arange(a.shape[0], dtype=a.dtype)
        dist_sq = (idx.unsqueeze(0) - idx.unsqueeze(1)) ** 2
        energy_before = (a * dist_sq).sum().item()
        a_sorted = a[perm[0]][:, perm[0]]
        energy_after = (a_sorted * dist_sq).sum().item()
        self.assertLess(energy_after, energy_before)

    def test_constant_channel_no_nan(self):
        """Constant / zero-variance channels (e.g. Solar night hours) must not produce NaNs."""
        x = torch.randn(2, 128, 19)
        x[:, :, 0] = 0.0
        x[:, :, 5] = 3.14
        model = ConFlux(ConFluxConfig.from_variant("mini", context_length=128, patch_size=8))
        out = model(x, pred_len=48, return_normalized=True)
        self.assertFalse(torch.isnan(out["point_pred"]).any())
        self.assertFalse(torch.isnan(out["quantiles_pred"]).any())

    def test_fourier_lookback_resampling_preserves_scale(self):
        """Appendix K resampling must change resolution without shrinking constant signals."""
        model = ConFlux(
            ConFluxConfig.from_variant(
                "mini",
                context_length=64,
                num_layers=1,
                d_model=16,
                d_ff=32,
                num_heads=4,
            )
        )
        for input_len in (16, 128):
            x = torch.full((2, input_len, 3), 3.5)
            resampled = model._align_lookback_fourier(x)
            self.assertEqual(resampled.shape, (2, 64, 3))
            self.assertTrue(torch.allclose(resampled, torch.full_like(resampled, 3.5), atol=1e-5))

    def test_arbitrary_lookback_vars_and_horizons(self):
        """Verify arbitrary L_in (Fourier resampling), non-divisible C, and arbitrary H."""
        cfg = ConFluxConfig.from_variant("mini", context_length=256, patch_size=16)
        model = ConFlux(cfg)

        for l_in, num_vars, pred_len in [(128, 7, 12), (256, 37, 96), (384, 50, 336)]:
            x = torch.randn(2, l_in, num_vars)
            out = model(x, pred_len=pred_len, return_normalized=True)
            self.assertEqual(out["point_pred"].shape, (2, pred_len, num_vars))
            self.assertEqual(out["quantiles_pred"].shape, (2, 21, pred_len, num_vars))
            self.assertEqual(out["quantiles_norm"].shape, (2, 21, pred_len, num_vars))

    def test_ablation_modes_and_backward_pass(self):
        """Verify full model, w/o Sort, w/o PiT, and w/o PiI all run forward + backward cleanly."""
        x = torch.randn(2, 128, 20)
        y = torch.randn(2, 48, 20)

        modes = [
            dict(enable_sorting=True, enable_patching_train=True, enable_patching_infer=True),
            dict(enable_sorting=False, enable_patching_train=True, enable_patching_infer=True),
            dict(enable_sorting=True, enable_patching_train=False, enable_patching_infer=True),
            dict(enable_sorting=True, enable_patching_train=True, enable_patching_infer=False),
        ]
        for mode in modes:
            cfg = ConFluxConfig.from_variant("mini", context_length=128, patch_size=8, **mode)
            model = ConFlux(cfg)
            criterion = MultiQuantileLoss(cfg.quantiles)

            model.train()
            out = model(x, pred_len=48, return_normalized=True)
            y_norm = (y - out["mean"]) / out["std"]
            loss = criterion(out["quantiles_norm"], y_norm)
            loss.backward()

            grad_ok = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            self.assertTrue(grad_ok)

            model.eval()
            with torch.no_grad():
                eval_out = model(x, pred_len=48)
                metrics = compute_forecast_metrics(eval_out["point_pred"], y)
                self.assertTrue(metrics["mse"] >= 0.0 and metrics["mae"] >= 0.0)


if __name__ == "__main__":
    unittest.main()
