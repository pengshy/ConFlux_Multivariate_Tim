# ConFlux (PyTorch Reproduction)

PyTorch reproduction of **ConFlux: Multivariate Time Series in Flux, One Unified Forecast in Confluence** (ICML 2026), implemented according to [ConFlux_Reproduction_Guide.md](ConFlux_Reproduction_Guide.md).

## Project Structure

- `conflux/config.py`: `ConFluxConfig` with `mini` (~2.11M), `small` (~6.53M), `base` (~29.43M), and `large` (~86.65M) presets. The implementation follows the exact Table 5 dimensions; the guide's rounded Mini/Small totals do not match those dimensions, while Base/Large do.
- `conflux/layers/revin.py`: Parameter-free RevIN instance normalization.
- `conflux/layers/variate_sorting.py`: Vectorized 5-association matrix computation + Graph Laplacian Fiedler vector spectral sorting + inverse permutation recovery.
- `conflux/layers/encoder.py`: `VariatePatchingEncoderLayer` and `VariatePatchingEncoder` with masked mean patching, Pre-LN MHA, copy unpatching with variate residual, and Pre-LN FFN.
- `conflux/layers/fourier_decoder.py`: `MultiQuantileFourierDecoder` (21 quantiles, orthonormal rFFT, learnable angular frequencies $\omega_k$ for arbitrary horizon $H$).
- `conflux/model.py`: End-to-end `ConFlux` model with Fourier-domain lookback length resampling (Appendix K) and ablation flags (Table 3).
- `conflux/losses.py`: 21-quantile Pinball Loss (`MultiQuantileLoss`) and MSE/MAE metrics.
- `conflux/data/`: Standard `.csv` / `.npy` / `.npz` loader (`dataset.py`) and synthetic correlated multivariate generator (`kernel_synth.py`).
- `scripts/train.py`: CLI for synthetic smoke tests, from-scratch training, fine-tuning, zero-shot evaluation, and ablations.
- `scripts/benchmark_efficiency.py`: Sorting locality verification, before/after association heatmaps, and scalability latency/memory benchmark through `C=1024`.
- `tests/test_conflux.py`: Comprehensive unit test suite.

## Quick Start

```bash
# Install dependencies
python -m pip install -r requirements.txt

# Run unit tests
python -m unittest discover -s tests -v

# Run quick synthetic training smoke test
python scripts/train.py --mode synthetic --variant mini --epochs 2 --context-len 128 --pred-len 48 --num-vars 32

# Run from-scratch training on a CSV/NPZ dataset (e.g., ETTh1.csv or PEMS04.npz)
python scripts/train.py --mode train --data-path path/to/ETTh1.csv --variant base --context-len 512 --pred-len 96

# Save sorting heatmaps and benchmark C = 32..1024
python scripts/benchmark_efficiency.py

# Sorting diagnostics only (useful on CPU)
python scripts/benchmark_efficiency.py --skip-benchmark
```

The synthetic smoke test validates forward/backward training without external data. Reproducing the paper's reported benchmark MSE/MAE still requires the official datasets, their exact split protocols, and the multi-source pretraining stage described in the guide.

## Verified Reproduction Scope

Validated on Python 3.12.3, PyTorch 2.9.1 (CPU), and NumPy 1.26.4:

- 6 unit tests pass, covering parameter counts, sorting invertibility/locality, constant channels, arbitrary `L/C/H`, Fourier resampling scale, ablations, and backward passes.
- Two-epoch synthetic Mini smoke run: test `MSE=0.7290`, `MAE=0.6773`.
- Checkpoint save/load and evaluation complete successfully.
- Sorting diagnostic reduces weighted squared locality distance from `393.48` to `135.41`; before/after heatmaps are saved under `artifacts/`.
- CPU median inference latency for Base (`L=2048`, `H=96`, `P=16`) scales from `11.08 ms` at `C=32` to `159.65 ms` at `C=1024`.

CUDA was unavailable in the validation environment, so GPU peak-memory targets and the paper's full pretraining/zero-shot benchmark tables remain unverified.
