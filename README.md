# Multi‑DQN Agentic Stock Trader

This project explores machine learning for market forecasting and options arbitrage at institutional scale. It combines three modeling approaches:

- ARIMA time‑series forecasting (classical ML)
- LSTM neural networks (deep learning)
- Multi‑DQN ensemble (reinforcement learning with multiple agents)

Trained predictions are evaluated under a Black‑Scholes options arbitrage framework to estimate PnL potential across many tickers and time periods.

Author: Brian Diarra

Not financial advice. Research and educational use only.

## Features

- End‑to‑end pipeline from raw intraday OHLCV CSVs to forecasts and profit evaluation
- Three ML approaches side‑by‑side: ARIMA, LSTM, and an ensemble of Multi‑DQN agents
- Reusable trading environment abstractions for RL (Gym/Gymnasium‑style)
- Batch evaluation of arbitrage across many stocks with institutional‑level volumes
- Artifacts saved per ticker (`predictions.csv`, `profit_stats.json`, model checkpoints)

## Repository Structure

```
agents/
  arima_agent/            ARIMA forecasting notebook
  lstm_agent/             LSTM forecasting notebook
  multidqn_agent/         Modern RL agent + environment
  multidqn_original/      Original RL code (kept for reference)
  profit_eval.ipynb       Portfolio‑level profit evaluation
analysis/
  model_analysis.ipynb    Additional analysis
environment/
  datasets/               OHLCV CSVs used for training/testing
  marketEnv.py            Legacy environment (reference)
docs/
 
submission_materials/     Reports and slides
README.md                 You are here
```

## How machine learning is used

- ARIMA (pmdarima): automatic order selection and daily resampled close forecasting per ticker.
- LSTM (Keras/TensorFlow): sequence modeling on price series to forecast near‑term movement.
- Multi‑DQN (Keras‑RL2 + Keras): three independent Deep Q‑Networks trained on a custom options environment, combined by ensemble voting/percent agreement.
- Profit evaluation: Black‑Scholes pricing computes expected payoff for buy‑call/buy‑put actions versus actual market movement to estimate arbitrage opportunity.

## Quickstart

### 1) Environment setup

```
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2) Data

Place OHLCV CSVs under `environment/datasets/` with columns at least: `id, date, time, open, high, low, close, volume`.

### 3) Train and predict (Multi‑DQN ensemble)

```
python agents/multidqn_agent/main.py
```

This will:
- Load each CSV under `environment/datasets/`
- Build an options trading environment
- Train three DQN agents and ensemble their predictions
- Write predictions to `results/<ticker>/predictions.csv`

### 4) ARIMA / LSTM forecasts

Open and run the notebooks:
- `agents/arima_agent/model.ipynb`
- `agents/lstm_agent/model.ipynb`

These save per‑ticker artifacts under `agents/trained_models/<ticker>/` (including `predictions.csv`).

### 5) Profit evaluation

Open and run `agents/profit_eval.ipynb`. It will:
- Read predictions per ticker
- Compute arbitrage metrics using Black‑Scholes
- Save `profit_stats.json` alongside predictions

## Results

Results, figures, and analysis are presented in the notebook:

- analysis/model_analysis.ipynb (rendered directly on GitHub)

## Examples

Run only on a subset of tickers by pre‑filtering files in `environment/datasets/`.

Artifacts you should expect per ticker (either under `results/<ticker>/` or `agents/trained_models/<ticker>/`):
- `predictions.csv`: columns include `date`, `actual`, and one or more model columns (`arima`, `lstm`, `multidqn`)
- `profit_stats.json`: aggregate metrics from Black‑Scholes evaluation

## Architecture (high‑level)

1. Data ingestion and feature engineering (`agents/multidqn_agent/data_manager.py`)
2. Options environment and reward shaping (`agents/multidqn_agent/stock_environment.py`)
3. Multi‑DQN training and ensemble (`agents/multidqn_agent/dqn_agent.py`, `ensemble_manager.py`)
4. Forecast export (`predictions.csv`) and evaluation (`agents/profit_eval.ipynb`)



## Notes on provenance and licenses

- The `agents/multidqn_original/` directory contains legacy/reference RL code retained for context. Third‑party copyright and license notices are preserved.
- All new/modified code and documentation in this repository are authored by Brian Diarra.

## Troubleshooting

- Keras‑RL2 naming bug with `Adam`: this code includes a minor workaround (`Adam._name = 'hey'`) to avoid a known issue.
- GPU/CPU differences: TensorFlow versions and device availability may change runtimes; CPU is fine for the included dataset sizes.

## License

This repository retains third‑party notices where required. All additional code and documentation by Brian Diarra.