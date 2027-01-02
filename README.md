# Germany electricity load forecasting

**How much electricity will Germany use in each hour of tomorrow?** This system answers that every morning, before the power auction closes at noon. It then scores itself against the grid operators' official forecast and retrains itself when it drifts. Live since 17 September 2026, on free cloud services only.

[![CI](https://github.com/laabidi-ahmed-ai/germany-electricity-load-forecasting-mlops/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/laabidi-ahmed-ai/germany-electricity-load-forecasting-mlops/actions/workflows/ci.yml)
![Python 3.11 and 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
[![MIT license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

- **[Live dashboard](https://germany-electricity-load-forecasting.streamlit.app)**: tomorrow's forecast and the running score. If it is asleep, press the button and give it a minute.
- **[Project story on Notion](https://app.notion.com/p/Germany-electricity-load-forecasting-a-forecasting-system-that-runs-and-repairs-itself-436b6937de808115902aff045361fadd)**: what I built, what went wrong and what I decided. It starts with a 2-minute version.

## Results: a lower error than the official forecast

| Average error | Hours | My model | Official forecast | Difference |
|---|---:|---:|---:|---:|
| **Live**, 30 days to 21 Dec 2026 | 645 | **1,736&nbsp;MW**<br>2.90&nbsp;% | 2,443&nbsp;MW<br>3.97&nbsp;% | **28.9&nbsp;% lower** |
| **Backtest**, one year to 29 Dec 2026 | 8,740 | **1,521&nbsp;MW**<br>2.85&nbsp;% | 2,096&nbsp;MW<br>3.92&nbsp;% | **27.4&nbsp;% lower** |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/live-record-dark.png">
  <img alt="Daily live forecast error from 4 November to 21 December 2026: my model averages 2.73 %, the official forecast 3.73 %" src="docs/images/live-record-light.png">
</picture>

- **A fair comparison.** Same hours, same task, and my forecast counts only if it was issued before the noon auction. The backtest replays each morning with the weather forecast that existed then (95 % interval: 20.7 to 33.7 % lower). It uses the code of v4, the live model since 1 January 2027. The live row and the chart are the record of v3, the model before it.
- **Far better than a simple rule.** In v4's cross-validation, the error is 50.6 % lower than "same hour last week", and the model wins all 12 months.
- **Not perfect.** In the 7 days to 21 December the official forecast was slightly better (1,460 against 1,516 MW). The backtest hours up to June 2026, half of the year, still use load values that SMARD corrected later. That flatters the model, so the live row is the stricter test. All limits: [docs/results.md](docs/results.md).

## How it works

```mermaid
flowchart LR
    S["SMARD<br/>load, official forecast"] --> I["Ingest<br/>every hour"]
    W["Open-Meteo<br/>weather"] --> I
    I --> DB[("Postgres<br/>data and models")]
    DB --> F["Forecast tomorrow<br/>every morning"]
    F --> M["Score it,<br/>check for drift"]
    M -->|"if a trigger fires"| R["Train a<br/>challenger"]
    R -->|"only if it wins"| DB
    DB --> D["Dashboard<br/>and API"]
```

GitHub Actions runs every job, so no computer of mine has to stay on. A LightGBM model forecasts from the load 2 and 7 days earlier, the calendar and the weather forecast. The live dashboard shows the result. The thick blue line is my forecast for tomorrow, the thin one my forecasts for the two days before, next to the actual load in black:

<a href="https://germany-electricity-load-forecasting.streamlit.app"><img alt="Live dashboard on 24 December 2026: actual load, official forecast, my past forecasts, and my forecast for the next day" src="docs/images/dashboard.png" width="620"></a>

## What makes it different

- **I lowered my own headline.** My first backtest said 25.2 %, but it used measured weather, which no real forecast has. I rebuilt it with the weather forecast that existed each morning and got 22.0 %. The table now says 27.4 %. On the same days the old inputs give 24.6 %, so the new holiday inputs bring 2.8 points. The rest is not from the inputs: the year is different, and so are some load values. Details: [the fair backtest](docs/engineering-log.md#11-the-fair-backtest-each-issue-replayed-with-the-weather-it-had), [the new inputs](docs/engineering-log.md#16-bridge-days-the-days-around-a-holiday-and-christmas)
- **Retraining has guardrails.** A new model must beat the live one by 3 % on data neither has seen, and its recipe must beat the simple rules. If it still does worse once live, it is rolled back. So far the system has trained ten challengers on its own. It rejected nine and promoted the tenth, v4, on 1 January 2027: I added the new inputs, the system decided. The check on v4's first live days is still open. Details: [the promotion policy](docs/engineering-log.md#12-the-promotion-policy-a-cv-gate-a-cooldown-and-a-check-on-the-live-record)
- **Real production problems, solved.** GitHub's scheduler ran the jobs 4 to 8 hours late, a new pandas release silently broke the drift check while every job stayed green, and the weather provider went down for hours. Each has a root cause and a fix. Details: [the incident log](docs/engineering-log.md#2-incident-log)
- **Nothing leaks from the future.** Each hour of tomorrow is forecast only from load at least 48 hours before that hour, and tests check this rule.
- **Safe to change.** More than 590 tests, 94 % test coverage (lines and branches together), locked dependencies for every scheduled job, CI and Docker, database migrations tested in CI on a real Postgres and rehearsed on a copy of production, and alerts on what the jobs do, not only on crashes.

## Tech stack

- **Model:** Python, pandas, LightGBM, MLflow (tracking and registry), Evidently (drift)
- **Data:** PostgreSQL (Neon), SQLAlchemy, Alembic migrations
- **Serving:** FastAPI, Streamlit, Docker
- **Operations:** GitHub Actions (CI and scheduled jobs), Datadog (metrics and alerts), pytest, ruff, uv lock file

## Run it locally

It needs Python 3.11 or newer. The data sources need no key, and without a database it uses a local SQLite file.

```bash
git clone https://github.com/laabidi-ahmed-ai/germany-electricity-load-forecasting-mlops.git
cd germany-electricity-load-forecasting-mlops
make setup                      # create .venv and install the locked versions
cp .env.example .env
make data features              # download the history since March 2021, build the features
make train register             # cross-validate, train, promote the first model
make forecast                   # forecast tomorrow
make dashboard                  # http://localhost:8501   (API: make serve, http://localhost:8000/docs)
```

Without `make`, use the commands in the [Makefile](Makefile). To run your own copy in the cloud for free: [docs/cloud-setup.md](docs/cloud-setup.md).

## Find your way around

| Where | What |
|---|---|
| [Project write-up on Notion](https://app.notion.com/p/Germany-electricity-load-forecasting-a-forecasting-system-that-runs-and-repairs-itself-436b6937de808115902aff045361fadd) | The whole story and the main decisions, in plain words |
| [docs/results.md](docs/results.md) | Every number, how it was measured, and its limits |
| [docs/design.md](docs/design.md) | Data, features, training and monitoring rules |
| [docs/engineering-log.md](docs/engineering-log.md) | What broke in production, why, and how it was fixed |
| [docs/operations.md](docs/operations.md), [docs/observability.md](docs/observability.md) | Runbook, metrics and alerts |
| `src/` | `data` (ingestion, database), `features`, `models`, `serving`, `monitoring` |
| `dashboard/`, `tests/`, `.github/workflows/` | Streamlit app, test suite, scheduled jobs and CI |

## Limits and next steps

- The model knows the nationwide holidays and the days around them, but no regional holidays. When I repeated the backtest on my computer, the day it lost most against the official forecast was Corpus Christi, a holiday in some states only. Next: regional holidays.
- The forecast needs load from SMARD. 3 of the 30 days to 21 December had no forecast on time, each time because that load was late. Since January 2027 the model estimates up to about five days of missing load itself. Such a forecast is less accurate, and after a longer outage there is none. Details: [late load](docs/engineering-log.md#17-a-forecast-also-when-smards-load-is-late).
- It gives one number per hour. Later: prediction intervals, a deep-learning comparison, and separate forecasts for Germany's four grid areas.

## License and data

Code: [MIT](LICENSE). Data: [Bundesnetzagentur | SMARD.de](https://www.smard.de/en/datennutzung) (CC BY 4.0) and [Open-Meteo.com](https://open-meteo.com/en/licence) (CC BY 4.0). Solo project by [Ahmed Laabidi](https://github.com/laabidi-ahmed-ai), not affiliated with any grid operator.
