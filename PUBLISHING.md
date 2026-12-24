# Publishing checklist (GitHub → LinkedIn)

## Repository settings
- **Name:** `insightcast-ai`
- **Description:** LSTM electricity-consumption forecasting with honest
  baseline benchmarking (MAPE/MAE/RMSE), an interactive dashboard and an
  AI assistant grounded in the experiment results.
- **Topics:** `machine-learning`, `deep-learning`, `lstm`, `time-series`,
  `forecasting`, `pytorch`, `data-science`, `electricity`, `dashboard`,
  `chatbot`
- **Visibility:** Public (so admissions committees can open it)

## Steps
1. Create the empty public repository on GitHub (no README/.gitignore —
   this project already has them).
2. Push this folder to it.
3. Enable the live dashboard: **Settings → Pages → Build and deployment →
   Source: Deploy from a branch → Branch: `main`, folder: `/docs`**.
   (`docs/` is a published copy of `dashboard/`; keep the two in sync.)
   The included GitHub Actions workflows in `.github/workflows/` are an
   alternative, but adding workflow files requires extra permission, so
   they may need to be created manually in the GitHub web UI.
4. Add the Pages URL as the repository **Website** (gear icon next to
   "About") and to the README top.
5. Pin the repository on your GitHub profile.
6. Post on LinkedIn using `LINKEDIN_POST.md`, attach
   `results/forecast_chart.png` and a dashboard screenshot, link the repo,
   then add the post to your profile's **Featured** section.
