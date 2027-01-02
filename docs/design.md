# Design

How the system works and why it is built this way. The numbers are in [results.md](results.md), the problems found after go-live in [engineering-log.md](engineering-log.md), and the day-to-day procedures in [operations.md](operations.md).

1. [The problem](#1-the-problem)
2. [The daily loop](#2-the-daily-loop)
3. [Architecture](#3-architecture)
4. [Data](#4-data)
5. [Model](#5-model)
6. [Monitoring and retraining](#6-monitoring-and-retraining)
7. [Configuration and secrets](#7-configuration-and-secrets)
8. [Glossary](#8-glossary)

## 1. The problem

Electricity cannot be stored at grid scale, so the grid must produce, every second, almost exactly what the country uses. Power plants need to know hours ahead how much to produce, and Germany's day-ahead auction closes at 12:00 Berlin time for every hour of the next day. So the useful question is: **how much electricity will Germany use tomorrow, hour by hour, as seen this morning?** A better answer means less wasted fuel, lower cost and a more stable grid.

The grid operators publish their own answer, the official day-ahead load forecast. This system forecasts the same hours and is scored against it.

## 2. The daily loop

| When (UTC) | Job | What it does |
|---|---|---|
| Every hour | `ingest` | Reads the newest load, official forecast and weather, checks them and stores them |
| 05:40, retries at 07:40 and 09:40 | `forecast` | Refreshes the data, then forecasts every hour of tomorrow, 00:00–24:00 Berlin time. If SMARD's load is late, the model estimates the missing hours first. A retry does nothing if a normal forecast exists; it replaces one made with estimated load as soon as the real load is there |
| After `forecast`, once a day | `monitor-retrain` | Scores past days against the real load and the official forecast, checks for drift, and trains a new model only if a trigger fires |
| On request | API | Returns the forecast (FastAPI) |
| Always | Dashboard | Shows forecasts, accuracy, drift and every retraining decision (Streamlit) |

An external scheduler starts the hourly and daily jobs on time through GitHub's API, and GitHub's own cron is the backup ([why](engineering-log.md#1-githubs-scheduler-ran-the-daily-jobs-48-hours-late)). A one-time `bootstrap` workflow fills the database and trains the first model ([cloud-setup.md](cloud-setup.md)).

## 3. Architecture

```mermaid
flowchart TD
    subgraph Sources["Free data sources"]
        A1["SMARD<br/>(actual load, official day-ahead forecast)"]
        A2["Open-Meteo<br/>(weather history and forecast)"]
    end

    B1["Hourly ingestion<br/>validate, then store"]

    subgraph Storage["Postgres (Neon)"]
        C1[("Load, forecasts, weather,<br/>monitoring events")]
        C2[("Models and MLflow registry")]
    end

    D1["Features: load lags, calendar, weather<br/>(only what is known at forecast time)"]

    subgraph Training["Training"]
        E1["Simple rules, then LightGBM"]
        E2["Tracking and registry (MLflow)"]
    end

    subgraph Serving["Serving"]
        F1["Daily batch forecast"]
        F2["FastAPI"]
    end

    subgraph Ops["Monitoring and retraining"]
        G1["Error against actual load<br/>and official forecast"]
        G2["Drift (Evidently)"]
        G3["Trigger, challenger,<br/>promote, keep or roll back"]
    end

    H1["Dashboard (Streamlit)"]

    A1 --> B1
    A2 --> B1
    B1 --> C1
    C1 --> D1
    D1 --> E1
    E1 --> E2
    E2 --> C2
    C2 --> F1
    C2 --> F2
    F1 --> G1
    C1 --> G2
    G1 --> G3
    G2 --> G3
    G3 --> E1
    G1 --> H1
    G2 --> H1
    F1 --> H1
```

Every arrow is a scheduled job or an API call, and every part runs on a free tier or on GitHub's runners. The runners are thrown away after each job, so the data, the models and the registry all live in the database.

| Stage | Code | Tools |
|---|---|---|
| Ingestion, validation, storage | `src/data/` | requests, SQLAlchemy, Alembic, Postgres (SQLite locally) |
| Features | `src/features/` | pandas, holidays |
| Training, cross-validation, registry | `src/models/` | LightGBM, MLflow |
| Serving | `src/serving/` | FastAPI, Docker, daily batch job |
| Scoring, drift, retraining, rollback, backtest | `src/monitoring/` | Evidently |
| Job metrics and alerts | `src/observability.py` | Datadog |
| Scheduling and CI | `.github/workflows/` | GitHub Actions, cron-job.org |
| Dashboard | `dashboard/` | Streamlit, Plotly |

## 4. Data

- **SMARD** (Bundesnetzagentur, the German network regulator): Germany's actual load and the official day-ahead load forecast, hourly, without an API key.
- **Open-Meteo:** hourly temperature, wind speed, solar radiation, cloud cover and humidity, as history (reanalysis, i.e. measured weather) and as forecast, without an API key.
- **Forecast fallback.** If Open-Meteo's main host fails twice, the same request goes to its previous-runs host. The two returned identical values when compared on 17 November 2026 (120 hours, all five variables, two cities): my own comparison, not something Open-Meteo documents.

**Geography.** Electricity is reported by grid zone, not by city. The target is the national load of SMARD region `DE`, Germany only; the market zone DE-LU also includes Luxembourg. The official forecast comes from the same region. Weather is sampled in Berlin, Hamburg, Munich, Cologne and Frankfurt and averaged; it is an input, never the target.

**Period.** From 1 March 2021. The pandemic before that is left out because its demand patterns are not representative.

**Values that change.** SMARD changes a load value after publishing it: the newest hours for about two days, and whole months about ten weeks after they end. `load_actual` holds the newest value the system has read. Since migration `0004`, `load_actual_revision` keeps every value it has read, with the time, as `load_forecast_official_revision` does for the official forecast since `0003`. The late monthly corrections are read once a day. They change no past score: the live scores and the backtests use the *early value* of each hour, the last one recorded within 7 days after it, while training and forecasts use the newest one ([engineering log §15](engineering-log.md#15-every-load-value-kept)).

**Checks.** Every batch is validated before it is stored: up to 3 rows with a value outside its plausible range are left out and the rest is stored, while 4 or more refuse the whole batch. A daily scan repairs old gaps ([engineering log §14](engineering-log.md#14-data-quality-weather-checks-a-daily-gap-scan-weather-fetch-errors-as-warnings)).

## 5. Model

**What a feature may know.** The forecast for tomorrow is normally issued at 05:40 UTC, when the newest known load is from about 04:00 UTC. Tomorrow's hours are 19 to 43 hours after that. So each hour of tomorrow is forecast only from load at least 48 hours before that hour, which also leaves 4 to 5 hours of slack for a late publication. One rule in `src/features/horizons.py` decides this by column name, for training and serving alike.

**When the load is late.** If load is missing that the forecast needs, and the gap is longer than 3 hours, the model first estimates the missing hours itself, with the same features and the same 48-hour rule. Then it forecasts tomorrow as usual. No second model is needed. The estimates are never stored as load. The limit: the load one week before every hour of tomorrow must be real, so the last hour of tomorrow is at most 168 hours after the newest load. Beyond that the job refuses. Method and accuracy: [engineering log §17](engineering-log.md#17-a-forecast-also-when-smards-load-is-late).

**The 23 features:**
- load at the same hour 2 days ago and 1 week ago (2);
- calendar in Berlin time: hour, weekday, month, day of year, weekend, nationwide public holiday, and sine and cosine of hour, weekday and month (12);
- the days around a nationwide holiday, also in Berlin time: bridge day (a Friday after a holiday or a Monday before one), day before a holiday, day after a holiday, and 22 December to 6 January (4) ([engineering log §16](engineering-log.md#16-bridge-days-the-days-around-a-holiday-and-christmas));
- average weather of the five cities (5): measured in training, forecast in use.

v4, live since 1 January 2027, is the first model with all 23. v3 and older models were trained without the four features for the days around a holiday, so v3 has 19. Every model keeps the features it was trained with and picks them by name. It is refused only if one of them is missing, or is a load value too recent for its horizon.

**Simple rules first.** "Same hour 2 days ago" and "same hour last week" set the bar. "Same hour yesterday" is not used: for tomorrow's forecast it would be a leak.

**LightGBM** with fixed settings. Early stopping on the last 10 % of the training period picks the number of trees; the model is then refit on every row with that number, so the most recent months are in it. Cross-validation, the backtest, challengers and the final model all use this same procedure.

**Validation.** Expanding-window cross-validation in time order: 12 folds of one month, each trained only on the data before it. Never a random split.

**Metrics.** MAE, RMSE and MAPE, and above all the error relative to the official forecast on the same hours.

## 6. Monitoring and retraining

Retraining here is a guarded pipeline, not online learning.

- **Scoring.** Every issued forecast is kept. An hour is scored with the latest forecast issued by its deadline: 12:00 Berlin on the day before. A later one is never scored. The share of hours with an on-time forecast is tracked too ([log §9](engineering-log.md#9-every-issued-forecast-kept-only-on-time-forecasts-scored)). A forecast made with estimated load is stored under its own horizon name, `d_plus_1_estimated`. It has the same deadline and counts like any other, because it is what the system said on time.
- **Three triggers:**
  - *Error:* the 7-day MAPE is above 4.0 % and the official forecast did no better on the same hours, or it is above 8.0 % whatever the official forecast did. A week that is hard for both is not decay ([log §10](engineering-log.md#10-a-hard-week-is-not-decay-the-error-trigger-now-checks-the-official-forecast)).
  - *Official forecast:* over 30 days, the model's MAE is more than 15 % above the official forecast's.
  - *Drift:* at least half of the monitored columns (the load lags and the weather), or the model's own predictions, moved by more than 0.25 (normed Wasserstein distance) from the same season in the training data. The limit was calibrated on past regime shifts, because Evidently's default flagged ordinary years.
- **Champion and challenger.** A fired trigger trains a challenger. It is compared with the champion on data that arrived after the champion's training period, up to 14 days. The challenger gets every feature that today's code builds for the horizon; the champion keeps the ones it was trained with. So this comparison also tests a new feature.
- **Two gates.** The challenger replaces the champion only if its MAE is at least 3 % lower on that data **and** the cross-validation of its recipe beats every simple rule. The promoted model is that recipe refit on all data.
- **Cooldown.** After a rejection, no new challenger for 7 days: daily retries of nearly the same comparison would sooner or later pass by luck.
- **Check after promotion.** After 7 full days of live forecasts, both models are replayed on the same inputs. If the new one's MAE is more than 5 % higher, the old one is promoted back automatically, once. For a day forecast with estimated load, both replays read the real load that came later. It is the same for both models and is used only to compare them.
- **By hand.** A model promoted by hand is never checked or rolled back by the system.
- **Every decision** goes to MLflow, to the monitoring-events table and to the dashboard.

Reasons, numbers and rehearsals: [engineering log §12](engineering-log.md#12-the-promotion-policy-a-cv-gate-a-cooldown-and-a-check-on-the-live-record).

## 7. Configuration and secrets

Settings are typed in `config/settings.py` and read from the environment: `.env` locally (copy `.env.example`), GitHub Secrets for the cloud jobs. The public dashboard gets its `DATABASE_URL` from the *Secrets* in its Streamlit settings. No secret is ever committed. The data sources need no key. The secrets are:

- `DATABASE_URL`: the Postgres connection string. Without it, everything runs on a local SQLite file.
- `MLFLOW_TRACKING_URI`: optional; the cloud jobs fall back to `DATABASE_URL`.
- `DD_API_KEY`: optional; job metrics go to Datadog only when it is set.
- The scheduler's token: a fine-grained GitHub token for this repository's Actions only, stored at cron-job.org and not in the repository. It can start and stop the workflows that write to production, so treat it as a production credential: if it leaks, revoke it at once ([operations.md](operations.md#setting-up-the-external-scheduler-once)).

The public dashboard connects with a read-only database role.

## 8. Glossary

- **Load:** electricity demand, in megawatts (MW).
- **Day-ahead (D+1) forecast:** a forecast made today for each hour of tomorrow.
- **Issue:** one forecast run; the issue time is when it was made.
- **TSO, control area:** a transmission system operator and its part of the grid. Germany has four.
- **Bidding zone:** a market area with one electricity price, here Germany and Luxembourg.
- **Drift:** recent data no longer looks like the data the model learned from.
- **Champion, challenger:** the model in production, and a newly trained candidate.
- **Backfill:** loading historical data in bulk.
