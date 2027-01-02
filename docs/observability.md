# Observability: job metrics and alerts in Datadog

GitHub e-mails you when a job **crashes**. It says nothing when a job **does not run**,
runs hours late, writes nothing, or keeps running while the model gets worse — and those
were the problems this system actually had ([engineering log](engineering-log.md)). So each job sends a handful of
metrics to Datadog when it ends, and Datadog monitors alert on them.

There is no Datadog agent: GitHub runners are temporary machines, so `src/observability.py`
POSTs the metrics to Datadog's HTTP API once per run. Without `DD_API_KEY` nothing is sent.

## What is sent

Every metric starts with `germany_load.` and carries the tags `job:<ingest|forecast|monitor>`
and `runner:github` (or `runner:local` from a laptop — filter on `runner:github`).

| Metric | Sent by | Meaning |
|---|---|---|
| `job.run` (tag `status:ok|failed`) | every job | 1 per run |
| `job.failed` | every job | 1 if the run failed (exception or a failed ingest step) |
| `job.duration_seconds` | every job | run time |
| `ingest.rows` (tag `step`) | ingest | rows written per step: `smard`, `smard_forecast`, `weather_archive` and `weather_forecast` in every run. The scanning run (02:00 UTC hour) adds `smard_gaps`, `smard_forecast_gaps` and `weather_archive_gaps` (normally 0) and `smard_corrections` (about 4,750, every hour it reads again, changed or not) |
| `ingest.dropped_rows` (tag `step`) | ingest | bad rows (a value outside its range) that the step left out of a stored batch; normally 0, at most 3. Every run that reads the same bad row counts it again. With 4 or more, the batch is refused: the step fails and this metric is not sent. The gap scan and the late corrections name their bad rows only in the log (`docs/operations.md`) |
| `ingest.step_failed` (tag `step`) | ingest | 1 if that step failed |
| `weather.forecast_fallback` (tag `step:weather_forecast`) | ingest | 1 if the weather forecast came from the fallback host (previous-runs-api.open-meteo.com), 0 if from api.open-meteo.com; sent only when the forecast fetch succeeded (`docs/operations.md`) |
| `weather.forecast_cover_hours` | ingest | hours from now to the newest stored weather-forecast hour; normally just over 47 to 71 (each fetch stores up to 23:00 UTC two days ahead). A failed forecast fetch is only a warning while the stored forecast reaches the end of tomorrow (Berlin), so this is what shows a forecast that keeps failing |
| `ingest.gap_hours` (tag `step:smard_gaps|smard_forecast_gaps|weather_archive_gaps`) | ingest | missing hours older than the overlap window that the daily gap scan found, before re-fetching them; sent only by the scanning run (02:00 UTC hour). 0 is normal; the same non-zero value every day is a hole the provider cannot fill (`docs/operations.md`) |
| `ingest.corrected_hours` (tag `step:smard_corrections`) | ingest | hours whose load SMARD had changed (or sent for the first time) since the last read, found by the nightly re-read of the last 200 days without the newest 48 hours; sent only by the scanning run. Expect 0 on most nights, and on the 11th of a month a whole month (672 to 745). A few hours are rare: late changes on six days from October to December 2026. It is sent also when it is 0, but only if every window was read and stored: a day without it means that the step did not run through, and the log says why (`docs/operations.md`) |
| `data.freshness_hours` | ingest | hours since the newest actual load hour |
| `weather.archive_age_hours` | ingest | hours since the newest stored weather-archive hour; normally −23 to +1 (archive-api returns rows up to 23:00 UTC of the current day). A failed archive fetch is only a warning up to 24, so this is what shows a real archive outage |
| `forecast.age_hours` | ingest | hours since the latest model forecast was issued (a watchdog for the forecast job) |
| `forecast.issued`, `forecast.hours`, `forecast.data_age_hours` | forecast | a forecast was stored; how many hours; how old the newest actual was at issue time |
| `forecast.deadline_margin_hours` | forecast | hours from the issue to its deadline (D+1: 12:00 Berlin the day before); in winter about +5 for the 05:40 run, +3 and +1 for its retries, an hour less in summer; negative = too late to be scored |
| `forecast.estimated_hours` | forecast | load hours the model had to estimate because SMARD's load was late; 0 for a normal forecast. Only the hours the forecast needs are estimated and counted: about 18 after one day without load, 24 after two, 67 after five. Sent with every stored forecast |
| `forecast.skipped` | forecast | a retry or a backup run found today's forecast already issued, or could not replace one made with estimated load; normal several times a day |
| `model.mape`, `official.mape`, `model.improvement_pct` (tag `window:7d|30d`) | monitor | live accuracy head-to-head |
| `forecast.on_time_pct` (tag `window:7d|30d`) | monitor | share of the window's hours that had a forecast issued by its deadline (any model version); the rest were late or missing |
| `drift.share` | monitor | share of monitored columns that drifted |
| `drift.unavailable` | monitor | 1 if the drift check could not run (it never fails the job, so this is the only signal) |
| `trigger.fired` (tag `trigger:error|official|drift`) | monitor | 1 if that retrain trigger fired |
| `retrain.ran`, `retrain.promoted` | monitor | champion/challenger ran (0 when the cooldown held the pass) / a challenger was promoted |
| `retrain.cv_gate_failed` | monitor | 1 if the challenger passed the holdout margin but its CV did not beat every baseline (engineering log §12); 0 on every other pass |
| `retrain.cooldown` | monitor | 1 if a trigger fired but the 7-day cooldown after a rejected challenger held the pass (nothing trained); 0 on every other pass |
| `retrain.rolled_back` | monitor | 1 on the pass in which the post-promotion check rolled a new champion back (engineering log §12); 0 on every other pass |
| `post_promotion.pending` | monitor | 1 while a new champion waits for its 7 scored target days (no new challenger is trained meanwhile); 0 otherwise |
| `post_promotion.improvement_pct` (tag `previous_version`) | monitor | the new champion's MAE against the previous one's, both replayed from the same inputs on the new champion's scored hours (+ = lower); only while a comparison exists |
| `monitor.skipped` | monitor | a later run found today's pass already recorded; normal, because the job starts after every `forecast` run |

## Setup (once, ~15 minutes)

### 1. Datadog account
Activate the Datadog offer from the GitHub Student Developer Pack and sign up. When asked
for a **region / site**, pick **EU** (`datadoghq.eu`) — the data and the jobs' database are
in Europe. Whatever you choose, note the address you land on: `app.datadoghq.eu` means the
site is `datadoghq.eu`; `app.datadoghq.com` means `datadoghq.com`; `us5.datadoghq.com`
means `us5.datadoghq.com`. Skip the agent-installation wizard: this project does not use
an agent.

### 2. API key
Datadog → your avatar (bottom left) → **Organization Settings → API Keys → + New Key**,
name it `github-actions`, copy the key. (An *API* key, not an *Application* key.)

### 3. GitHub
Repository → **Settings → Secrets and variables → Actions**:
- **Secrets** tab → *New repository secret*: `DD_API_KEY` = the key.
- **Variables** tab → *New repository variable*: `DD_SITE` = your site (e.g. `datadoghq.eu`).
  It is not a secret; if you leave it out, `datadoghq.eu` is assumed.

### 4. Check that metrics arrive
Actions → **ingest** → *Run workflow*. In the log of the *Ingest* step, the last lines
should include `sent N metric(s) to Datadog`. In Datadog → **Metrics → Explorer**, type
`germany_load.` — the metrics appear within a minute or two. (`could not send ... 403`
in the log = wrong key or wrong `DD_SITE`.)

## Monitors (alerts)

Datadog → **Monitors → + New Monitor → Metric**. For each monitor below: switch the query
to the code editor (the `</>` button next to the query), paste the query, set the
thresholds, the *no data* option, a name, and in the message add `@your-email@example.com`
so the alert e-mails you. Create them in this order.

| # | Name | Query | Alert when | No data |
|---|---|---|---|---|
| 1 | Ingest stopped | `sum(last_3h):sum:germany_load.job.run{job:ingest,runner:github} < 1` | below 1 | **Notify if data is missing for more than 180 minutes** |
| 2 | Actual load data is stale | `min(last_2h):max:germany_load.data.freshness_hours{runner:github} > 6` | above 6 (warning 4.5) | off |
| 3 | No forecast today | `min(last_1h):max:germany_load.forecast.age_hours{runner:github} > 25` | above 25 (warning 24.5) | off |
| 4 | Model error trigger fired | `max(last_1d):max:germany_load.trigger.fired{trigger:error,runner:github} > 0.5` | above 0.5 | off |
| 5 | A job failed | `max(last_1h):max:germany_load.job.failed{runner:github} by {job} > 0.5` | above 0.5 — choose **Multi Alert** (one alert per job) | off |
| 6 | Drift check unavailable | `max(last_1d):max:germany_load.drift.unavailable{runner:github} > 0.5` | above 0.5 | off |
| 7 | Champion rolled back | `max(last_1d):max:germany_load.retrain.rolled_back{runner:github} > 0.5` | above 0.5 | off |
| 8 | Weather archive is behind (optional) | `min(last_2h):max:germany_load.weather.archive_age_hours{runner:github} > 24` | above 24 (warning 12) | off |
| 9 | Weather forecast running out (optional) | `max(last_2h):max:germany_load.weather.forecast_cover_hours{runner:github} < 24` | below 24 (warning 36) | off |

Why these nine:
1. **Ingest stopped** — the external scheduler or the token broke; nothing else notices.
   No metrics at all for 3 h is itself the alert (the "no data" option).
2. **Stale data** — ingest runs but SMARD stopped publishing (or a step keeps failing).
   Normal freshness is 1–3 h, because SMARD publishes with a delay. This monitor is also the
   alert for a SMARD outage: the forecast job stays green and estimates the missing load
   (engineering log §17), so it does not alert by itself.
3. **No forecast today** — the forecast is normally issued around 05:42 UTC; if the next one
   is missed, the ingest run at 06:20 UTC reports an age of ~24.6 h (warning) and the 07:20
   run ~25.6 h (alert). The hourly ingest reports this age, so the alert works even when
   the forecast job never started. The day is not lost yet: `forecast` runs again at 07:40
   and 09:40 UTC, and a retry that works ends the alert. The age counts from the last
   forecast, so on the day after a 09:40 retry the alert comes only at 11:20 UTC, after the
   deadline.
4. **Model error trigger fired** — the retrain code fires the error trigger when the
   champion's 7-day MAPE is over its horizon's limit (4.0 % for D+1, 3.5 % for the rolling
   day-ahead model) and the official forecast did no better on the same hours, or when it
   is over twice that limit whatever the official forecast did (a backstop, so a broken
   model in a week that is hard for both still fires). Datadog relays that decision instead
   of repeating the threshold, so the alert and the trigger cannot disagree, and a week that
   is hard for both forecasts alerts only past the backstop. The retrain loop reacts on its
   own; this tells a human it is happening.
5. **A job failed** — overlaps with GitHub's e-mails, but puts every signal in one place.
   On a failing morning `forecast` runs three times, so it can send up to three e-mails.
6. **Drift check unavailable** — the drift check is allowed to fail without failing the
   monitor job (so accuracy is still scored), which also means a broken drift check stays
   green on GitHub. This happened once: a new pandas major broke Evidently's import
   (engineering log §2).
7. **Champion rolled back** — the post-promotion check found a new champion clearly worse
   than the one it replaced on its first live days and promoted the old one back (engineering log
   §12). The loop has already acted; this tells a human, who decides whether the
   rollback stands (`docs/operations.md`, *A champion was rolled back*). The gauge is 1
   only on the pass that rolled back and 0 on every other pass, so with *no data* off and
   a one-day window the monitor returns to OK by itself a day later.
8. **Weather archive is behind** (optional) — a failed archive fetch is only a warning
   while the stored archive is at most 24 h old (engineering log §14), so single provider errors
   (a 500, a 429 from the shared GitHub runner IPs) no longer turn `ingest` red. Above 24 h
   the step fails again and monitor 5 fires anyway; this monitor names the cause, and its
   warning at 12 h comes earlier. Normal values are −23 to +1 h.
9. **Weather forecast running out** (optional) — a failed weather-forecast fetch is only a
   warning while the stored forecast still reaches the end of tomorrow (Berlin), the hour
   the forecast validation requires (engineering log §14). So a green `weather_forecast` step
   still means the next D+1 forecast has its weather, but a provider that keeps refusing
   shows only as warnings until that runs out. Normal values are just over 47 to 71 h:
   each successful fetch stores up to 23:00 UTC two days ahead. The end of tomorrow is at
   least 24 h away except in the last hour of a Berlin day (two hours on the night of the
   spring clock change), and at midnight it moves a day ahead. So below 24 h the step is
   failing, or fails at the next Berlin midnight at the latest unless a fetch succeeds;
   monitor 5 fires then too, and this monitor names the cause. The warning at 36 h means
   at least 11 hours without a successful forecast fetch while the step may still be
   green. `max(last_2h)` alerts only when every value of the last 2 hours was low, so one
   successful fetch clears it.

Use **Test Notifications** (bottom of the monitor page) once to check the e-mail arrives.

The CV gate, the cooldown and a pending post-promotion check get no monitor: they are
routine states of the retrain loop, and monitor 4 already tells a human when the error
trigger fires. They are on the dashboard and in the events table. `retrain.cv_gate_failed`,
`retrain.cooldown` and `post_promotion.pending` are sent on every pass as 0 or 1, so a
monitor added on them later recovers by itself.

`forecast.estimated_hours` gets no monitor: monitor 2 reports the late load hours earlier, and a
retry replaces the forecast when the load comes in time.

`ingest.dropped_rows` gets no monitor either: the rest of the batch is stored, and later
runs read the hour again. Neither does `ingest.corrected_hours`: corrections are normal, and
the next night reads everything again. Several days without a value are a reason to read the log.

## Dashboard

Datadog → **Dashboards → New Dashboard** (name: *Germany load forecasting*). Add these
widgets (*Add widgets* → type → paste the query in the code editor):

| Widget | Type | Query |
|---|---|---|
| Model vs official MAPE (7 d) | Timeseries | `max:germany_load.model.mape{window:7d}` and `max:germany_load.official.mape{window:7d}` |
| Model vs official MAPE (30 d) | Timeseries | same with `window:30d` |
| Data freshness (h) | Query Value | `max:germany_load.data.freshness_hours{runner:github}` |
| Weather archive age (h) | Query Value | `max:germany_load.weather.archive_age_hours{runner:github}` |
| Weather forecast cover (h) | Query Value | `min:germany_load.weather.forecast_cover_hours{runner:github}` |
| Gap-scan missing hours | Timeseries (bars) | `max:germany_load.ingest.gap_hours{runner:github} by {step}` |
| Late load corrections (hours) | Timeseries (bars) | `max:germany_load.ingest.corrected_hours{runner:github}` |
| Forecast age (h) | Query Value | `max:germany_load.forecast.age_hours{runner:github}` |
| Forecast deadline margin (h) | Timeseries | `min:germany_load.forecast.deadline_margin_hours{runner:github}` |
| Estimated load hours per forecast | Timeseries (bars) | `max:germany_load.forecast.estimated_hours{runner:github}` |
| On-time forecasts (%) | Timeseries | `min:germany_load.forecast.on_time_pct{runner:github} by {window}` |
| Drift share | Timeseries | `max:germany_load.drift.share{runner:github}` |
| Rows ingested per step | Timeseries (bars) | `sum:germany_load.ingest.rows{runner:github} by {step}` |
| Bad rows left out per step | Timeseries (bars) | `max:germany_load.ingest.dropped_rows{runner:github} by {step}` |
| Job duration (s) | Timeseries | `max:germany_load.job.duration_seconds{runner:github} by {job}` |
| Failed jobs | Timeseries (bars) | `sum:germany_load.job.failed{runner:github} by {job}` |
| Monitor status | Monitor Summary | the monitors above |

## Turning it off
Delete the `DD_API_KEY` secret: the jobs keep working and simply stop sending metrics.
