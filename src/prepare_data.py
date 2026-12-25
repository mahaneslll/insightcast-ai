"""Prepare daily electricity-consumption data from the UCI household dataset.

Source: Individual Household Electric Power Consumption (UCI Machine Learning
Repository, CC BY 4.0). Minute-level readings from one household in Sceaux,
France, Dec 2006 - Nov 2010.
Download: https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "household_power_consumption.txt"
OUT = ROOT / "data" / "daily_energy.csv"


def main() -> None:
    df = pd.read_csv(RAW, sep=";", na_values="?", low_memory=False)
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S"
    )
    df = df.drop(columns=["Date", "Time"])
    numeric = [
        "Global_active_power", "Global_reactive_power", "Voltage",
        "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3",
    ]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.set_index("datetime").sort_index()

    # Global_active_power is in kW sampled every minute -> kWh = kW / 60.
    # Sub-metering columns are in Wh per minute -> kWh = Wh / 1000.
    daily = pd.DataFrame({
        "energy_kwh": df["Global_active_power"].resample("D").sum(min_count=1) / 60.0,
        "kitchen_kwh": df["Sub_metering_1"].resample("D").sum(min_count=1) / 1000.0,
        "laundry_kwh": df["Sub_metering_2"].resample("D").sum(min_count=1) / 1000.0,
        "heating_ac_kwh": df["Sub_metering_3"].resample("D").sum(min_count=1) / 1000.0,
        "voltage_mean": df["Voltage"].resample("D").mean(),
        "readings": df["Global_active_power"].resample("D").count(),
    })

    # Drop days with too many missing minute readings (incomplete days would
    # look like artificially low consumption).
    before = len(daily)
    daily = daily[daily["readings"] >= 1300].drop(columns="readings")
    daily = daily.replace([np.inf, -np.inf], np.nan).dropna()

    # Calendar features help the model learn weekly / yearly seasonality.
    idx = daily.index
    daily["dow_sin"] = np.sin(2 * np.pi * idx.dayofweek / 7)
    daily["dow_cos"] = np.cos(2 * np.pi * idx.dayofweek / 7)
    daily["month_sin"] = np.sin(2 * np.pi * idx.month / 12)
    daily["month_cos"] = np.cos(2 * np.pi * idx.month / 12)
    daily["is_weekend"] = (idx.dayofweek >= 5).astype(float)

    daily.index.name = "date"
    daily.to_csv(OUT)
    print(f"Daily rows kept: {len(daily)} of {before}")
    print(f"Range: {daily.index.min().date()} -> {daily.index.max().date()}")
    print(daily["energy_kwh"].describe().round(2).to_string())
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
