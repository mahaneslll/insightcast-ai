# ⚡ InsightCast AI — Electricity Forecasting Assistant

An end-to-end machine-learning project that forecasts next-day household
electricity consumption with an **LSTM neural network**, benchmarks it honestly
against simple baselines, and explains the results through an **AI assistant**
(dashboard chat panel + optional LLM API integration).

**Live dashboard:** https://mahaneslll.github.io/insightcast-ai/

![Actual vs forecast](results/forecast_chart.svg)

## Results (untouched test period, 213 days)

| Model | MAPE % | MAE (kWh) | RMSE (kWh) |
|---|---:|---:|---:|
| **LSTM (this project)** | **17.46** | **3.87** | **5.32** |
| 7-day moving average | 18.38 | 4.02 | 5.40 |
| Persistence (tomorrow = today) | 19.23 | 4.50 | 6.42 |
| Seasonal naive (same day last week) | 25.93 | 5.57 | 7.30 |

The LSTM improves MAPE by **about 5%** over the strongest baseline (7-day moving average, 18.38%) and by 9.2% over persistence (19.23%). The edge over the 7-day average is modest and could partly reflect the specific 213 test days. Absolute
error is relatively high because this is a *single household*: one heater, one
holiday, or one laundry day changes consumption dramatically, unlike
city-level demand which averages out across thousands of homes.

## What the project does

1. **Data preparation** (`src/prepare_data.py`) — aggregates 2M+ minute-level
   smart-meter readings into 1,418 daily records, drops incomplete days, and
   adds calendar features (day of week, month, weekend).
2. **Forecasting model** (`src/train_lstm.py`) — a PyTorch LSTM reads the past
   30 days (consumption, sub-metering for kitchen/laundry/heating, voltage,
   calendar features) and predicts tomorrow's total consumption in kWh.
3. **Honest evaluation** — chronological 70/15/15 train/validation/test split
   (no future leakage), scaling fitted on training data only, early stopping
   on validation loss, and comparison against three baselines using
   **MAPE, MAE and RMSE**.
4. **Dashboard** (`dashboard/index.html`) — KPI cards, actual-vs-forecast
   chart, model comparison table, recursive 7-day forecast, and a chat
   assistant whose answers are grounded in the real experiment results.
5. **LLM API chatbot** (`src/chatbot_api.py`) — ask free-form questions about
   the results through any OpenAI-compatible API. The metrics are injected
   into the prompt so the model explains *this* experiment instead of
   inventing numbers.

## Dataset

[UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
(CC BY 4.0) — minute-level measurements from one household in Sceaux, France,
Dec 2006 – Nov 2010, averaging 26.2 kWh/day. The prepared daily dataset is
included at `data/daily_energy.csv`.

## Run it yourself

Requires Python 3.12 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1) Download household_power_consumption.zip from the UCI page above,
#    unzip it into data/, then:
python src/prepare_data.py

# 2) Train the LSTM and regenerate results/ + chart
python src/train_lstm.py

# 3) Open the dashboard
open dashboard/index.html        # macOS; use xdg-open on Linux

# 4) (Optional) Chat with the results via an LLM API
export LLM_API_KEY="your-key"    # never commit this
python src/chatbot_api.py "Why is MAPE still high? How can I improve it?"
```

## Limitations & next steps

- Single-household data is noisy; adding **weather (temperature)** and
  **holiday calendars** is the most promising improvement, since heating/AC
  is a large share of consumption.
- Try GRU / Transformer architectures and hourly (instead of daily) targets.
- The 7-day forecast is recursive, so uncertainty compounds each day;
  prediction intervals would communicate this better.
- Generalise the pipeline to any time-series CSV (sales, air quality,
  city-level demand) — the dashboard and evaluation code are already
  domain-agnostic.

## Tech stack

Python · PyTorch · pandas · NumPy · Matplotlib · vanilla JS dashboard ·
OpenAI-compatible LLM API
