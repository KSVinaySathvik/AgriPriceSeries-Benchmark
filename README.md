# AgriPriceSeries Benchmark

This repository contains the code for benchmarking deep time-series models on daily modal prices of agricultural commodities in Indian APMC markets. It was developed at the Game Theory Lab, IISc, as part of work with the Karnataka State Agricultural Marketing Board (KSAMB) on short-term price forecasts for policy.

The benchmark covers eight models (PatchTST, iTransformer, TimesNet, N-BEATS, xLSTM-Mixer, DLinear, LSTM, GNN-LSTM), eight training losses (MSE, MAE, Huber, quantile, DILATE, TILDE-Q, TDAlign, FreDF) and forecast horizons from 7 to 120 days, on every crop and state dataset.

## Paper

**Benchmarking Deep and Foundation Models for Agricultural Crop Price Forecasting**
Geetha Charan, Kodur Sai Vinay Sathvik, Manojkumar Patil, V. Priyanka, Rohit P Suresh, Samip Poudel, Piyush Kumar, PVL Gayathri, Mayank Ratan Bhardwaj, Y. Narahari

[PDF](paper/agripriceseries-preprint.pdf) · arXiv version coming soon

The paper benchmarks five deep time-series architectures, seven zero-shot time-series foundation models and classical baselines on AgriPriceSeries, 20 crop–state combinations across 10 crops (2014–2025), at horizons of 7 to 120 days. Zero-shot foundation models, led by Toto 2.0, are the most accurate family at every horizon. Two case studies, the October 2024 tomato price spike at Kolar and the 2025 maize price crash in Karnataka, examine what price-only forecasts could have signalled ahead of each event.

## Evaluation

Daily mandi prices are highly persistent, so a forecast that copies the last observed price already scores well on level metrics such as R², RMSE and MAPE. In our benchmark, deep models tuned with Bayesian optimization often failed to beat this naive forecast once it was measured properly. The evaluation is built around this:

- Every metric is computed on the nth-day forecast (the prediction made h days ahead), in nominal prices.
- MASE divides the model's error by the error of the persistence forecast, so MASE < 1 means the model adds information beyond the last known price.
- R2_market averages R² per market, because pooling markets with very different price levels inflates R².
- Metrics are reported both on all days and on reported days only, excluding imputed prices.

## Repository Structure

- **Preprocessing.ipynb**: cleaning of the raw APMC data, grade filtering, outlier detection and PCHIP imputation.
- **run.py**: a single run (preprocess, train, evaluate).
- **scripts/**: the full sweep (`sweep_fast.sh`), the multi-GPU task runner, result summarization, and recomputation of metrics from saved predictions.
- **configs/**: per-model YAML hyperparameters and per-horizon configs.
- **src/data_provider/**: conversion of the CSVs to tensors, scaling, splits and datasets.
- **src/engine/**: trainers (standard and sliding-window), evaluator and metrics.
- **src/models/** and **src/losses/**: the models and losses listed above, each registered by name.
- **tests/**: checks of the metric definitions (no GPU needed).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q        # metric definitions, no GPU needed
```

The sweep needs a CUDA GPU. `torch_geometric` is only used by `gnn_lstm`, but `src/models/__init__.py` imports every model, so it has to be installed.

## Data

The datasets are not in this repository (about 600 MB, some files over GitHub's 100 MB limit). Place them under `data/pchip_better_impute/`, one folder per crop:

```
data/pchip_better_impute/
├── Tomato/
│   ├── tomato_karnataka_2008_2026.csv
│   └── ...
├── Onion/
└── ...
```

Each CSV is in long format, one row per (date, market):

| Column | Description |
|---|---|
| `Date` | `DD-MM-YYYY` |
| `Period` | market identifier (APMC market + district) |
| `temperature_2m_K_mean/max/min`, `dewpoint_temperature_2m_K_mean`, `total_precipitation_m_sum`, `surface_solar_radiation_Jm2_sum`, `total_cloud_cover_frac_mean`, `evaporation_m_sum_abs` | daily weather covariates |
| `Arrivals` | daily arrivals |
| `Modal Price` | target |

Missing values are filled with PCHIP interpolation in `Preprocessing.ipynb`. The pivoted data must have no NaNs.

## Running the sweep

```bash
bash scripts/sweep_fast.sh
```

| Option | Default |
|---|---|
| Models | `patchtst, timesnet, xlstm_mixer, itransformer, nbeats` |
| Losses | `tildeq_loss, mse` |
| Setting | `multivariate` |
| Training | `normal` (`sliding` also supported) |
| Horizons | `7, 15, 30, 60, 120` days |
| Data dir | `data/pchip_better_impute` |
| Output dir | `results/sweep_pchip` |

Overrides:

```bash
bash scripts/sweep_fast.sh \
  --data-dir data/pchip_better_impute \
  --out-dir results/my_sweep \
  --models patchtst,itransformer \
  --losses mse,tildeq_loss \
  --horizons 7,30
```

The script writes one `python3 run.py ...` command per CSV × setting × model × loss × training × horizon to `tasks.txt`, skipping runs that already have a `results.csv` (so an interrupted sweep can be resumed). `scripts/parallel_runner.py` then runs the tasks; GPU usage is set with environment variables:

```bash
NUM_GPUS=2 JOBS_PER_GPU=8 bash scripts/sweep_fast.sh
```

Finally `scripts/summarize_results.py` writes `<out-dir>/sweep_summary.csv`, one row per crop × dataset × model × horizon × loss.

Run outputs go to:

```
results/sweep_pchip/<crop>/<dataset>_original/<model>/<training>/h<horizon>/<setting>_<loss>/
```

## Metrics

All metrics are computed on the nth-day forecast: for horizon h, the prediction made h days ahead, for every test day and market, in nominal price units. `results.csv` has two rows:

| Scope | Meaning |
|---|---|
| `multivariate` | all test days and markets |
| `multivariate_real` | only days with reported prices (imputed days excluded) |

Columns: `MAE, MSE, RMSE, MAPE, MSPE, RSE, CORR, R2, R2_market, COV, MASE, loss`.

- MASE is the model's MAE divided by the MAE of a persistence forecast (the last price known when the forecast was made). MASE < 1 means the model beats the naive forecast.
- R2 pools all markets together and is inflated by differences in price level across markets. R2_market is the mean of per-market R² and is the one to report. Markets with constant test prices are skipped.

After changing a metric, rebuild every `results.csv` from the saved predictions without retraining:

```bash
python3 scripts/recompute_metrics.py results/sweep_pchip
python3 scripts/summarize_results.py results/sweep_pchip
```

## Single run

```bash
python run.py \
  --config configs/patchtst_config.yaml \
  --data_path data/pchip_better_impute/Tomato/tomato_karnataka_2008_2026.csv \
  --processed_dir data/processed/Tomato/tomato_karnataka_2008_2026/normal \
  --output_dir results/single/patchtst_h30 \
  --setting multivariate \
  --model patchtst \
  --loss tildeq_loss \
  --training_method normal \
  --pred_len 30
```

Command-line flags override the YAML config. Other useful flags: `--seq_len`, `--epochs`, `--learning_rate`, `--reprocess` (rebuild cached tensors) and `--smoke_test`.

## Configs

| File | Used for |
|---|---|
| `configs/<model>_config.yaml` | hyperparameters for `normal` training |
| `configs/config_best_h{7,15,30,60,120}_flat.yaml` | per-horizon configs for `sliding` training |
| `configs/experiment.yaml` | default when `--config` is not given |

Default split: train 2014-01-01 to 2022-12-31, validation 2023, test 2024-01-01 to 2025-12-31. Change it in the YAML or with `--train_start`, `--train_end`, etc.

## Adding a model or loss

- Model: subclass `ForecastModel` in `src/models/`, decorate with `@register_model("name")` and import it in `src/models/__init__.py`. `forward(x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None)` returns `[B, pred_len, C]`.
- Loss: add a function in `src/losses/`, decorate with `@register_loss("name")` and import it in `src/losses/__init__.py`. It takes `(pred, target)` and returns a scalar.
