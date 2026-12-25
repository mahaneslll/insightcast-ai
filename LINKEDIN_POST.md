# LinkedIn post draft — InsightCast AI

> Attach: `results/forecast_chart.png` + a screenshot of the dashboard.
> Pin the post / add it to the Featured section of your profile.

---

⚡ Can an LSTM predict tomorrow's electricity consumption?

I built **InsightCast AI**, an end-to-end project that forecasts next-day
household energy use and explains its own results with an AI assistant.

What I did:
• Aggregated 2M+ minute-level smart-meter readings into 1,418 daily records
• Trained a PyTorch LSTM on a 30-day input window (consumption, sub-metering,
  voltage, calendar features)
• Evaluated honestly: chronological train/validation/test split, no future
  leakage, early stopping
• Benchmarked against persistence, seasonal-naive and moving-average baselines
• Built a dashboard with a chat assistant grounded in the real results, plus
  an LLM API integration for free-form questions

Results on 213 unseen test days:
📉 LSTM: 17.5% MAPE · 3.87 kWh MAE
📊 Best baseline (7-day moving average): 18.4% MAPE — the LSTM improves on it by about 5%, and on persistence (19.2%) by 9.2%

The most interesting lesson: a single household is *noisy*. One heater or one
holiday changes everything, so the next step is adding weather and holiday
features — temperature drives heating demand.

Code: https://github.com/mahaneslll/insightcast-ai
Live dashboard: https://mahaneslll.github.io/insightcast-ai/

#MachineLearning #DeepLearning #LSTM #TimeSeries #DataScience #Python
#PyTorch #ArtificialIntelligence #EnergyData
