"""Ask an LLM API questions about the forecasting results.

The assistant is grounded in results/metrics.json: the real numbers from the
experiment are injected into the prompt so the model explains *this* project
instead of inventing generic answers.

Usage (any OpenAI-compatible API works):
    export LLM_API_KEY="your-key"
    export LLM_BASE_URL="https://api.openai.com/v1"   # optional
    export LLM_MODEL="gpt-4o-mini"                     # optional
    python src/chatbot_api.py "Why is MAPE still high? How can I improve it?"
"""
import json
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]


def ask(question: str) -> str:
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        raise SystemExit("Set LLM_API_KEY first (never hard-code a key in code).")
    base_url = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")

    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    context = {
        "dataset": metrics["dataset"],
        "window_days": metrics["window_days"],
        "metrics": metrics["metrics"],
        "forecast_next_7_days": metrics["forecast_next_7_days"],
    }

    response = requests.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are the InsightCast AI assistant. Answer questions "
                        "about this electricity-forecasting project using ONLY "
                        "the experiment results below. If a number is not in "
                        "the results, say so instead of guessing.\n\n"
                        + json.dumps(context, indent=2)
                    ),
                },
                {"role": "user", "content": question},
            ],
            "temperature": 0.3,
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


if __name__ == "__main__":
    print(ask(" ".join(sys.argv[1:]) or "Summarize the results."))
