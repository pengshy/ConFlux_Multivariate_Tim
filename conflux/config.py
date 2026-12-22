from dataclasses import dataclass
from typing import Optional, Tuple


DEFAULT_QUANTILES_21: Tuple[float, ...] = (
    0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
    0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99,
)


@dataclass
class ConFluxConfig:
    """Configuration for ConFlux (see Table 5 and Appendix G of the paper)."""

    patch_size: int = 16
    context_length: int = 2048
    pred_length_base: int = 720
    num_layers: int = 9
    num_heads: int = 8
    d_model: int = 512
    d_ff: int = 2048
    dropout: float = 0.1
    num_freq_bins: Optional[int] = None
    quantiles: Tuple[float, ...] = DEFAULT_QUANTILES_21
    # Variate Sorting hyperparameters (Appendix A)
    mi_bins: int = 16
    trend_kernel: int = 25
    anomaly_z_thresh: float = 2.5
    association_weights: Tuple[float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0)
    # Ablation flags (Table 3)
    enable_sorting: bool = True
    enable_patching_train: bool = True
    enable_patching_infer: bool = True

    @classmethod
    def from_variant(cls, variant: str = "base", **kwargs) -> "ConFluxConfig":
        presets = {
            "mini": dict(num_layers=3, num_heads=4, d_model=256, d_ff=512),
            "small": dict(num_layers=6, num_heads=6, d_model=336, d_ff=768),
            "base": dict(num_layers=9, num_heads=8, d_model=512, d_ff=2048),
            "large": dict(num_layers=12, num_heads=12, d_model=768, d_ff=3072),
        }
        key = variant.lower()
        if key not in presets:
            raise ValueError(f"Unknown ConFlux variant '{variant}'. Expected one of {list(presets.keys())}.")
        params = {**presets[key], **kwargs}
        return cls(**params)
