# Implied Volatility Prediction

An end-to-end research codebase for predicting implied volatility (IV) surfaces on NIFTY 50 index options. The project explores multiple modelling strategies, from statistical baselines to deep learning for reconstructing missing IV values across a volatility surface given market data and auxiliary features.

## Problem Statement

Given a dataset of NIFTY 50 option contracts containing:
- Auxiliary features `X0`–`X41`
- Underlying asset price (`underlying`)
- Partially observed call/put IV columns indexed by strike price (e.g. `call_iv_26100`, `put_iv_25100`)

The task is to predict the missing IV values across the volatility surface. The core challenge is that IV values across different strikes must satisfy no-arbitrage and convexity constraints, and the test distribution may differ from the training distribution (market regime shift).

## Approaches

**Statistical baselines**
- Volatility smile interpolation with k-NN median blending (`statistical/vol_surface_interpolation.py`)
- Multi-method ensemble: weighted k-NN + quantile matching + cross-validation surface smoothing (`statistical/enhanced_statistical.py`)
- Regime-aware adjustment from a reference surface using regime-invariant volatility relationships (`statistical/regime_aware_baseline.py`)

**Deep learning (PyTorch)**
- Residual MLP with batch normalisation, dropout, and quantile-based dynamic clipping (`models/mlp_residual.py`)
- GPU-accelerated variant of the residual MLP with explicit CUDA placement and smile interpolation (`models/mlp_residual_gpu.py`)
- MLP with GELU activations, scaled-sigmoid IV output, and Ridge ensemble blend with Savitzky-Golay surface smoothing (`models/mlp_sigmoid_ensemble.py`)
- 2-layer LSTM with residual FC head for sequential modelling (`models/lstm_pytorch.py`)
- K-fold calibration network with stacking: volatility surface baseline + residual correction (`models/nn_calibration_kfold.py`)

**Research prototypes**
- Keras/TensorFlow LSTM pipeline with GridSearchCV and lookback-window hyperparameter optimisation (`research/keras_lstm/`)
- Theoretical calibration framework: Black-Scholes + Vasicek interest rate + Local Volatility model, implemented with `tf_quant_finance` and trained via Databricks/MLflow (`research/calibration_paper/`)

**Post-processing techniques**
- Savitzky-Golay surface smoothing
- Dynamic moneyness-based IV bounds
- Global surface convexity enforcement

## Repository Structure

```
ImpliedVolatility/
├── models/             PyTorch model implementations (MLP, LSTM, calibration)
├── statistical/        Statistical and regime-aware prediction approaches
├── research/
│   ├── keras_lstm/     Keras LSTM pipeline with hyperparameter search
│   └── calibration_paper/  Theoretical option pricing calibration (Databricks)
├── utils/              Evaluation, output validation, and comparison utilities
├── data/               Input data (test set)
└── outputs/
    ├── predictions/    Model prediction outputs
    ├── reference/      Reference/baseline surface
    └── plots/          Training history visualisations
```

## Data

`data/test_data.parquet` — option contract records with ~42 auxiliary features (`X0`–`X41`), `underlying` price, and partially observed call/put IV columns. Each IV column is named by side and strike (e.g. `call_iv_26100`). Cells where IV is `NaN` are the prediction targets.

The full training dataset is not included in this repository; scripts expect it as a parquet file at a configurable path.

## Outputs

| File | Description | Produced by |
|---|---|---|
| `outputs/predictions/vol_surface_predictions.csv` | Best overall predictions | `models/mlp_sigmoid_ensemble.py` |
| `outputs/predictions/statistical_predictions.csv` | Statistical baseline predictions | `statistical/vol_surface_interpolation.py` |
| `outputs/predictions/sigmoid_ensemble_predictions.csv` | Sigmoid MLP + ensemble variant | `models/mlp_sigmoid_ensemble.py` |
| `outputs/reference/baseline_predictions.csv` | Reference surface (provided with dataset) | — |

## Setup

```bash
pip install -r requirements.txt
```

> **Note:** `research/calibration_paper/` additionally requires `tensorflow`, `tf_quant_finance`, `pyspark`, and a Databricks environment with MLflow configured.

## Usage

Run any model script directly from the repo root, pointing at the data path:

```bash
# Statistical baseline
python statistical/vol_surface_interpolation.py

# Residual MLP (CPU)
python models/mlp_residual.py

# Residual MLP (GPU)
python models/mlp_residual_gpu.py

# LSTM (PyTorch)
python models/lstm_pytorch.py

# Evaluate predictions against reference surface
python utils/evaluate.py

# Validate output format
bash utils/output_validation.sh
```
