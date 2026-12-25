"""Train an LSTM to forecast next-day household electricity consumption.

Method (kept deliberately honest and reproducible):
- Chronological split only (70% train / 15% validation / 15% test).
  Random shuffling would leak the future into training.
- Scaler statistics are computed on the training period only.
- The LSTM is compared against three simple baselines: persistence
  (tomorrow = today), seasonal naive (tomorrow = same day last week),
  and a 7-day moving average.
- Metrics: MAPE (%), MAE and RMSE (kWh), all on the untouched test period.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "daily_energy.csv"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

SEED = 42
WINDOW = 30          # use the past 30 days to predict the next day
HIDDEN = 64
EPOCHS = 80
BATCH = 32
LR = 1e-3
FEATURES = [
    "energy_kwh", "kitchen_kwh", "laundry_kwh", "heating_ac_kwh",
    "voltage_mean", "dow_sin", "dow_cos", "month_sin", "month_cos",
    "is_weekend",
]
TARGET = "energy_kwh"


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_pred - y_true
    return {
        "mape_percent": float(np.mean(np.abs(err) / np.abs(y_true)) * 100),
        "mae_kwh": float(np.mean(np.abs(err))),
        "rmse_kwh": float(np.sqrt(np.mean(err ** 2))),
    }


class Forecaster(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.lstm = nn.LSTM(n_features, HIDDEN, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1, :])).squeeze(-1)


def make_sequences(values: np.ndarray, target_idx: int):
    xs, ys = [], []
    for i in range(WINDOW, len(values)):
        xs.append(values[i - WINDOW:i])
        ys.append(values[i, target_idx])
    return np.array(xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    df = pd.read_csv(DATA, parse_dates=["date"]).set_index("date")
    values = df[FEATURES].to_numpy(dtype=np.float64)
    target_idx = FEATURES.index(TARGET)
    n = len(df)
    train_end, val_end = int(n * 0.70), int(n * 0.85)

    # Scale using training-period statistics only.
    mean = values[:train_end].mean(axis=0)
    std = values[:train_end].std(axis=0) + 1e-9
    scaled = (values - mean) / std

    x_all, y_all = make_sequences(scaled, target_idx)
    # Sequence i predicts row WINDOW + i, so split by predicted row index.
    pred_rows = np.arange(WINDOW, n)
    tr = pred_rows < train_end
    va = (pred_rows >= train_end) & (pred_rows < val_end)
    te = pred_rows >= val_end

    def loader(mask, shuffle=False):
        ds = torch.utils.data.TensorDataset(
            torch.tensor(x_all[mask]), torch.tensor(y_all[mask]))
        return torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=shuffle)

    model = Forecaster(len(FEATURES))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    best_val, best_state, patience = math.inf, None, 0

    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in loader(tr, shuffle=True):
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = np.mean([
                loss_fn(model(xb), yb).item() for xb, yb in loader(va)])
        if val_loss < best_val - 1e-5:
            best_val, patience = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 12:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    def predict(mask):
        with torch.no_grad():
            preds = torch.cat([model(xb) for xb, _ in loader(mask)]).numpy()
        return preds * std[target_idx] + mean[target_idx]

    y_test = df[TARGET].to_numpy()[pred_rows[te]]
    test_dates = df.index[pred_rows[te]]
    energy = df[TARGET].to_numpy()
    rows = pred_rows[te]

    results = {
        "LSTM": metrics(y_test, predict(te)),
        "Persistence (tomorrow = today)": metrics(y_test, energy[rows - 1]),
        "Seasonal naive (same day last week)": metrics(y_test, energy[rows - 7]),
        "7-day moving average": metrics(
            y_test, np.array([energy[r - 7:r].mean() for r in rows])),
    }

    preds = pd.DataFrame({
        "date": test_dates,
        "actual_kwh": y_test,
        "lstm_kwh": predict(te),
        "seasonal_naive_kwh": energy[rows - 7],
    })
    preds.to_csv(RESULTS / "predictions.csv", index=False)

    # Recursive 7-day forecast from the end of the dataset. Non-target
    # features are held at their last-30-day mean; calendar features advance.
    history = scaled[-WINDOW:].copy()
    recent_mean = scaled[-30:].mean(axis=0)
    future = []
    last_date = df.index[-1]
    for step in range(1, 8):
        with torch.no_grad():
            p = model(torch.tensor(history[None], dtype=torch.float32)).item()
        future.append({
            "date": str((last_date + pd.Timedelta(days=step)).date()),
            "forecast_kwh": float(p * std[target_idx] + mean[target_idx]),
        })
        nxt = recent_mean.copy()
        nxt[target_idx] = p
        d = last_date + pd.Timedelta(days=step)
        nxt[FEATURES.index("dow_sin")] = math.sin(2 * math.pi * d.dayofweek / 7)
        nxt[FEATURES.index("dow_cos")] = math.cos(2 * math.pi * d.dayofweek / 7)
        nxt[FEATURES.index("month_sin")] = math.sin(2 * math.pi * d.month / 12)
        nxt[FEATURES.index("month_cos")] = math.cos(2 * math.pi * d.month / 12)
        nxt[FEATURES.index("is_weekend")] = float(d.dayofweek >= 5)
        history = np.vstack([history[1:], nxt])

    summary = {
        "dataset": {
            "source": "UCI Individual Household Electric Power Consumption",
            "days": int(n),
            "start": str(df.index.min().date()),
            "end": str(df.index.max().date()),
            "mean_daily_kwh": float(df[TARGET].mean()),
            "test_days": int(te.sum()),
            "test_start": str(test_dates.min().date()),
            "test_end": str(test_dates.max().date()),
        },
        "window_days": WINDOW,
        "metrics": results,
        "forecast_next_7_days": future,
        "recent_actual_vs_lstm": [
            {"date": str(d.date()), "actual": float(a), "lstm": float(p)}
            for d, a, p in zip(preds["date"][-90:], preds["actual_kwh"][-90:],
                               preds["lstm_kwh"][-90:])
        ],
    }
    (RESULTS / "metrics.json").write_text(json.dumps(summary, indent=2))
    torch.save(model.state_dict(), RESULTS / "lstm_model.pt")

    # Chart for the README / LinkedIn post.
    tail = preds.tail(60)
    plt.figure(figsize=(11, 4.2))
    plt.plot(tail["date"], tail["actual_kwh"], label="Actual", lw=1.8)
    plt.plot(tail["date"], tail["lstm_kwh"], label="LSTM forecast", lw=1.8)
    plt.plot(tail["date"], tail["seasonal_naive_kwh"],
             label="Seasonal naive", lw=1.2, ls="--", alpha=0.8)
    plt.ylabel("Electricity consumption (kWh/day)")
    plt.title("InsightCast AI - actual vs forecast (last 60 test days)")
    plt.legend(frameon=False)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(RESULTS / "forecast_chart.svg", dpi=200)
    plt.savefig(RESULTS / "forecast_chart.png", dpi=200)

    print(json.dumps(results, indent=2))
    print("Next 7 days:", future)


if __name__ == "__main__":
    main()
