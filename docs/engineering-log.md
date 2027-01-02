# Engineering log: problems found in production and how they were fixed

What broke, or turned out to be wrong, after the system went live, with the root cause, the fix and the numbers behind each decision. New here? Read §1, §11 and §12.

| § | Topic | Outcome |
|---|---|---|
| [1](#1-githubs-scheduler-ran-the-daily-jobs-48-hours-late) | GitHub's scheduler ran the daily jobs 4–8 hours late | External scheduler, chained jobs, once-per-day guards |
| [2](#2-incident-log) | Incident log | Every incident with cause and fix |
| [3](#3-the-retraining-loop-exercised-on-live-data) | The retraining loop on live data | Ten challengers trained: nine rejected, the tenth promoted (v4, 1 January 2027) |
| [4](#4-alerting-from-github-e-mails-me-on-a-crash-to-monitors-on-what-the-jobs-do) | Alerting | Monitors on what the jobs do, not only on crashes |
| [5](#5-from-the-next-24-hours-to-the-official-task-the-calendar-day-d1-champion) | From "the next 24 hours" to the official task | The model now forecasts tomorrow's calendar day |
| [6](#6-locked-dependencies-a-new-release-can-no-longer-change-production) | Locked dependencies | A new library release can no longer change production |
| [7](#7-refitting-after-early-stopping-measured) | Refitting after early stopping | Measured first, then merged |
| [8](#8-leftover-timescaledb-hypertables-converted-to-plain-tables) | Leftover TimescaleDB tables | Migration `0002`, rehearsed on a copy of production |
| [9](#9-every-issued-forecast-kept-only-on-time-forecasts-scored) | Every issued forecast kept | Migration `0003`; only on-time forecasts are scored |
| [10](#10-a-hard-week-is-not-decay-the-error-trigger-now-checks-the-official-forecast) | A hard week is not decay | The error trigger also looks at the official forecast |
| [11](#11-the-fair-backtest-each-issue-replayed-with-the-weather-it-had) | The fair backtest | The headline went from 25.2 % to an honest 22.0 % (November 2026; newer run in §16) |
| [12](#12-the-promotion-policy-a-cv-gate-a-cooldown-and-a-check-on-the-live-record) | The promotion policy | Two gates, a cooldown and an automatic rollback |
| [13](#13-the-api-follows-champion-changes) | The API follows champion changes | No restart needed; `/health` says when data is stale |
| [14](#14-data-quality-weather-checks-a-daily-gap-scan-weather-fetch-errors-as-warnings) | Data quality | Weather checks, a daily gap scan, provider errors as warnings, single bad values left out |
| [15](#15-every-load-value-kept) | Every load value kept | Migration `0004`: a value that SMARD replaces later is no longer lost. Its late corrections are read every night, and no past score changes |
| [16](#16-bridge-days-the-days-around-a-holiday-and-christmas) | Bridge days and Christmas | Four new inputs: 4.0 % lower error over three test years, 65 % lower on bridge days. With them, the retraining loop promoted its first model, v4, on 1 January 2027. Its check on live days is still open |
| [17](#17-a-forecast-also-when-smards-load-is-late) | Late load | The model estimates missing load itself. Tested on 360 past mornings with load up to 5 days late, it still beat the official forecast on average |

The system went live on 17 September 2026. Some problems only show up when a system runs unattended for weeks, so the approach was: **observe first, measure, then fix** — as long as a problem could not corrupt data. The ingest jobs are incremental and idempotent (each re-reads an overlap window before the last stored hour — 48 h of load, 7 days of archived weather — and upserts), so a re-run does not duplicate rows and a late or failed run mostly delays data: gaps inside the overlap window are repaired on the next run, and older holes by a daily gap scan (§14). Training, `bootstrap` and retrain runs are not idempotent: each one creates a new model version. That made it safe to leave the system alone and collect real evidence before changing anything.

## 1. GitHub's scheduler ran the daily jobs 4–8 hours late

**What we observed (18 Sep – 14 Oct, measured from the Actions run history).** GitHub's `schedule` trigger is best-effort, and on the free runners it was consistently late:

| Job | Scheduled | What actually happened |
|---|---|---|
| `forecast` | daily 05:40 UTC | ran on all 27 days, but **4.0–7.8 h late** (median 5.6 h; typically 11:00–13:30 UTC) |
| `monitor-retrain` | daily 06:00 UTC | ran on all 27 days, 4.1–8.1 h late |
| `ingest` | 24 runs/day | **4.5 runs/day on average** (2–7); median gap 5.1 h, longest 10.5 h |

**Why it was left running for four weeks.** Nothing was lost: the forecast job ingests fresh data itself before forecasting, and ingestion catches up on every run. Waiting turned "cron is sometimes late" into numbers — it was *always* late, by a stable 4–8 hours, rather than occasionally skipped — which decided the fix (a platform limitation, not a bug in our code, so no amount of retrying inside GitHub helps).

**How it affected the work.**

1. **The forecast arrived too late to be useful.** Germany's day-ahead electricity auction closes at 12:00 Berlin time. A forecast meant to inform that decision was published after the auction closed on 26 of 27 days.
2. **Coverage and scoring.** Each forecast covers the 24 hours after the latest published actual. Because the start time wandered by up to ~3 hours from one day to the next, consecutive forecast windows sometimes overlapped and sometimes left hours with no forecast at all (those hours are simply never scored). Where windows overlapped, the later forecast replaced the earlier one for the same hour — a shorter lead time that slightly flatters the live score.
3. **Freshness.** With ~4–5 ingests a day, the actuals on the dashboard were often 5–10 hours old.

**The fix.**

- An **external scheduler** (cron-job.org, free) calls GitHub's `workflow_dispatch` API on time: `ingest` every hour, `forecast` at 05:40 UTC. Since 23 December 2026 it also starts `forecast` at 07:40 and 09:40 UTC, so one failed run no longer loses the day (§2, 3 Dec). It uses a fine-grained token for this repository's Actions only. GitHub's cron stays as a backup.
- **`monitor-retrain` is chained** to the forecast (`workflow_run`), so it starts the moment the forecast finishes instead of guessing a time slot. A later cron remains as a backup.
- **Once-per-day guards** (`batch_forecast --once-per-day`, `retrain --once-per-day`): a late backup run or a retry sees that today's forecast / monitoring pass already exists and exits without doing anything. Without them, the backup would re-issue the forecast at midday and bring back problem 2. A manual run with `force` still re-forecasts on purpose. For these guards a day starts at 05:00 UTC. Until December 2026 it started at midnight, and a backup that came after midnight could take the place of the 05:40 run (§2, 2 and 16 Dec).

**Resolved later (§5):** forecasting the 24 hours *after the latest actual* is not the same as forecasting *tomorrow's calendar day*, which is what the official forecast and the auction use. The calendar-day (D+1) champion removes the remaining overlap/gap effect and makes the official comparison the same task (same target day); the weather information is still not equal ([results.md](results.md)).

**Resolved later (§9):** problem 2's replacement is gone too. Every issue is now kept, and an hour is scored with the latest issue made by its deadline: a late re-issue can no longer flatter the live score, and a forecast that arrives after the auction no longer counts at all.

## 2. Incident log

| Date (2026) | What happened | Root cause | Fix |
|---|---|---|---|
| 18 Sep | `forecast` failed with `NoDataError` (`load_lag_24` missing) | SMARD published one hour of load late, leaving a hole in recent history; the job correctly refused to forecast from incomplete data | Now **bridges gaps of up to 3 missing hours** by interpolation for serving only (never written back as actuals) and logs which hours it filled. Longer gaps stopped the forecast until January 2027; now the model estimates them (§17) |
| 18 Sep – 14 Oct | Scheduled jobs 4–8 h late, ingest ~4–5×/day | GitHub's best-effort cron (§1) | External trigger + chained monitor + once-per-day guards |
| 1 Oct | `ingest` #74 failed: "Could not parse SQLAlchemy URL" | The `DATABASE_URL` secret was pasted in TOML form (with quotes) and with the dashboard's read-only user | Secret replaced with the writer URL, no quotes; jobs and the public dashboard now use separate database roles (write vs read-only) |
| 1 Oct | Dashboard error after a deploy: `module 'dashboard.queries' has no attribute 'WINDOWS_DAYS'` | Streamlit Cloud reloaded the new `app.py` but kept the previous version of an imported module in memory | Rebooting the app; after any deploy that changes `dashboard/`, reboot once and check it loads |
| 5 Oct | `ingest` #95 failed on the Open-Meteo forecast request | Open-Meteo returned a body that was not JSON four times in ~7 s; the old retry waits (1.5 s, 2.3 s, 3.4 s) were too short to ride out the hiccup. The next run succeeded and backfilled, so no data was lost | Retries now wait 3 s, 9 s and 27 s, also retry HTTP 429 (rate limited), and the error names the HTTP status, content type and start of the body instead of only "Expecting value" |
| 30 Oct (detected) | Drift check silently unavailable; CI #17 failed on `test_compute_drift_with_real_evidently` | Every job installs its dependencies fresh, and `pandas>=2.1` had no upper bound: pip picked up pandas 3, whose removed internals Evidently still imports. The monitor job is designed to survive a drift error (accuracy is still scored), so it stayed green; only CI's fresh install exposed it. A laptop with an older environment passed | `pandas>=2.1,<3` in every dependency file until Evidently supports pandas 3, and a `drift.unavailable` metric with its own Datadog alert, so a broken drift check can no longer look green. The next CI run then failed on Python 3.12 only: NumPy 2.5 (which needs Python 3.12+) deprecates something pandas 2.x still does, so `numpy<2.5` joined the cap - production runs Python 3.11 and could not install NumPy 2.5. The caps fixed these two packages; the lock file (§6) fixes the cause |
| 2 Nov | `ingest` failed from 13:20 UTC for hours: Open-Meteo returned 503 "The service is overloaded" | A provider outage. In `forecast`, the same ingest runs as the first step, so a failure there would have skipped the forecast even though SMARD data was fresh and the target day's weather was already stored (each ingest stores 3 days of weather forecast) | `forecast` now runs the forecast step even when only that refresh failed, and the job still ends red. The forecast's own checks remained the safety net: it refused a too-old latest actual or gaps over 3 h (until January 2027, §17), and it fetches missing target-day weather itself, failing if Open-Meteo cannot supply it |
| 11–17 Nov | `ingest` red at times on the Open-Meteo forecast request, about 13 of 42 runs on 16–17 Nov. Forecasts stayed on time | `api.open-meteo.com` (157.90.83.168) was at times unreachable from GitHub runners: the TLS handshake never completed. urllib3 reports this as `Read timed out. (read timeout=10.0)`, where 10 s is the connect timeout, so it first looked like a provider stall. In the same runs, `archive-api` (5.9.98.12) answered, and from a home PC the request took 0.4 s. PR #10 (one request for all cities, a capped retry policy, the daily monitor pass surviving a failed refresh) did not remove it: retries in the same run cannot reach the host | PR #11: after two short tries, the forecast falls back to `previous-runs-api.open-meteo.com/v1/forecast`, on the server that kept answering. The two hosts returned identical values when compared on 17 Nov (our comparison, not a documented guarantee). Datadog's `weather.forecast_fallback` counts how often the fallback serves; `forecast`'s timeout went from 30 to 40 min so the worst case keeps half the job's time free |
| 18 and 20 Nov | `ingest` #1087 red: archive-api answered HTTP 500; `forecast` #101's refresh red: HTTP 429 (rate limited). The forecasts were issued on time | Provider errors. Open-Meteo's free limits are "applied by IP addresses and application", fewer than 10,000 calls a day ([terms](https://open-meteo.com/en/terms), read 21 Nov 2026), and GitHub runners share IPs. Our own ~60 requests a day are a small part of that (the page does not say how a request for five locations is counted). The 7-day overlap refilled the archive on the next run, so the red runs were noise | A failed archive fetch is now a warning while the stored archive is at most 24 h old; above that, or if the data fails validation, the step still fails. Datadog gets the archive's age (`weather.archive_age_hours`), so a real outage is still seen (§14) |
| 22 Nov | `ingest` #1209 red: the weather forecast fetch got HTTP 429 (rate limited) on both Open-Meteo hosts. The archive's 429 in the same run was already only a warning | Provider rate limits on the shared GitHub runner IPs (see 18 and 20 Nov). Every hourly run fetches the forecast again, so a single failed fetch is noise | The same rule now covers the forecast step: a failed forecast fetch is a warning while the stored forecast reaches the end of tomorrow (Berlin), the hour its validation requires, and red after that. Datadog gets `weather.forecast_cover_hours` (§14) |
| 24–25 Nov | No forecast issued on time for 25 and 26 Nov: `forecast` #109 to #111 red | SMARD stopped publishing: every series ended at 23 Nov 09:00 UTC. A D+1 forecast needs the load 48 h before each of tomorrow's hours, so the job refused to run, as designed. #112 worked on 25 Nov at 15:58 UTC, after the noon deadline, so it is stored but not scored | Since January 2027 the model estimates the missing load itself, so an outage of this length no longer costs the day (§17). No second model is needed |
| 26 Nov – 15 Dec | 9 `ingest` runs red on 6 nights, all started between 00:20 and 01:20 UTC. Later the same night the runs were green again, and the morning forecasts were made | One bad value refused a whole batch. 3 of the 9 logs were read (#1301, #1772 and #1797), and all three say the same: `1 shortwave_radiation values outside [0, 1200]` in the weather forecast, so 1 value stopped 600 rows. The value itself is unknown: the log shows neither the value nor its city and hour | Up to 3 bad rows are now left out and the rest is stored, for load, official forecast and weather. The log names the hour, the city and the value of each one (§14) |
| 2 and 16 Dec | The day's forecast was made at about 00:15 and 01:30 UTC, 4 to 5 hours too early, with an older weather forecast. Both forecasts were on time and are scored | GitHub started the previous day's backup cron 18 to 20 hours late, at 00:13 and 01:28 UTC (`forecast` #124 and #151). The once-per-day guard compared UTC dates, so it saw a new day without a forecast, and the backup made one. The normal 05:40 runs (#125 and #152) then found a forecast and did nothing | For the guard, a day now starts at 05:00 UTC, so a backup after midnight belongs to the day before and does nothing. `monitor-retrain` uses the same guard. Replayed on the 135 `forecast` runs from 16 Oct to 22 Dec, the new rule gives these two forecasts back to the 05:40 runs and changes nothing else |
| 3 Dec | No forecast issued on time for 4 Dec: `forecast` #126 (05:30 UTC, a late backup) and #127 (05:40 UTC) red | SMARD's load was late. The newest hour was 2 Dec 15:00 UTC, but a forecast for 4 Dec needs the load up to 2 Dec 22:00 UTC. The hourly `ingest` still found nothing newer at 07:20 UTC (#1493). At 09:20 UTC (#1495) it had the load up to 3 Dec 01:00 UTC, without a gap. That was enough, 1 h 40 min before the deadline, but no run tried again | The external scheduler now starts `forecast` at 05:40, 07:40 and 09:40 UTC; the later runs do nothing if the forecast exists. On 3 Dec the 09:40 run would have had the load it needed. With the load of 07:20 UTC, the 07:40 run would have failed too. Since January 2027 the 05:40 run makes a forecast also with late load, and a later run replaces it when the load is there (§17) |

## 3. The retraining loop, exercised on live data

The guarded retraining path ran for real in October:

- **5–8 October:** the 7-day MAPE rose above the 3.5 % trigger (up to 3.94 %). **11 October:** half of the monitored columns drifted, which fired the drift trigger (this autumn it is mostly weather columns — wind speed, cloud cover, humidity — that move away from the reference period).
- Each time a **challenger was trained** and compared with the champion on hours neither had trained on. It did not beat the champion by the required 3 % margin, so the **champion (v1) was kept** and the decision was logged to MLflow and the events table.
- Both forecasts were worse in that period: the official forecast's 7-day MAPE reached 4.75 %, against 3.94 % for the model. A week that is hard for everyone, rather than a model that has gone stale, is exactly the case the anti-churn margin exists for: retraining on it would not have helped.
- The same comparison was re-run every day (five "kept" between 5 and 11 October). That repetition is itself a risk; the cooldown of §12 now spaces it out.
- **December:** triggers fired again, with the cooldown in place. Four challengers were trained, on 4, 11, 18 and 25 December: exactly one a week instead of one a day. None replaced v3. The last of them, the ninth since October, had 2.1 % lower MAE than v3, less than the 3 % it needs.
- **1 January 2027:** the tenth challenger, the first that a regular pass trained with the four inputs of §16, was compared with v3. It had 8.2 % lower MAE than v3 and was promoted: v4. So the loop has trained ten challengers on its own, rejected nine and promoted one. v2 and v3 were promoted by hand (§5, §7).

## 4. Alerting: from "GitHub e-mails me on a crash" to monitors on what the jobs do

The scheduler problem in §1 ran for four weeks and was found by reading the Actions history by hand: no job ever *failed*, so nothing alerted. The same blind spot covers a job that never starts, an ingest that runs but writes nothing, data that stops arriving, or a model that slowly degrades. Crash e-mails cannot see any of those.

So each job now reports a few metrics to **Datadog** when it ends — rows written per step, data freshness, forecast age, job duration and outcome, live model and official MAPE, drift share, trigger states and retrain decisions (`src/observability.py`). There is no agent (runners are temporary); the job POSTs to Datadog's HTTP API, and a Datadog outage is logged but can never fail a job. Seven monitors alert by e-mail:

| Monitor | Catches |
|---|---|
| Ingest stopped (no run for 3 h) | the external scheduler or its token broke |
| Actual load data stale (> 6 h) | SMARD stopped publishing, or an ingest step keeps failing |
| No forecast today (forecast older than 25 h) | the forecast job never ran — reported by the *hourly ingest*, so it works even when the forecast job cannot report anything |
| Model error trigger fired (7-day MAPE over the champion's limit and the official forecast no better, or over twice the limit) | the model is degrading (the retrain loop reacts; this tells a human) |
| A job failed | any failure, per job, in the same place as everything else |
| Drift check unavailable | a drift check that errors but, by design, does not fail the monitor job |
| Champion rolled back | the post-promotion check demoted a new champion (§12): the loop already acted, a human should know |

Setup and the exact monitor queries: [observability.md](observability.md). Without the `DD_API_KEY` secret nothing is sent, so local runs, tests and forks are unaffected.

## 5. From "the next 24 hours" to the official task: the calendar-day (D+1) champion

**The problem.** The first champion forecast the 24 hours after the latest published actual. The official forecast covers *tomorrow's calendar day*. Close, but not the same task — every "the model beats the official forecast" claim needed a caveat.

**What was built.** A second horizon, `d_plus_1`: every morning, all of tomorrow 00:00–24:00 Berlin time (23 or 25 hours on clock-change days). Tomorrow's hours are 19–43 h after the latest actual, so `load_lag_24` would be leakage and is dropped; the information cutoff is 48 h, leaving 4–5 h of slack for a late SMARD publication, and the forecast refused to run if the latest actual was too old to cover the whole day (since January 2027 the model estimates the missing load, §17). Serving, retraining, drift monitoring and the backtest all follow the **champion's** horizon. Building it surfaced two details worth knowing: "same hour yesterday" is itself a leaking *baseline* for D+1 (replaced by "same hour 2 days ago"), and computing "tomorrow" as "midnight + 24 h" picks the wrong day on the autumn clock change (fixed with calendar dates, and tested).

**How it was decided.** Changing the task is a product decision, not something the automatic retraining should do, so the model was first trained in an *evaluate-only* run (`bootstrap` with `horizon=d_plus_1`, `promote` off) and judged on evidence: does it beat honest baselines (cross-validation) and, above all, the official forecast on the same task (one-year backtest)? Its error is naturally higher than v1's (2.88 % vs 2.44 % CV MAPE) because it forecasts further ahead with less information — comparing those two numbers would be comparing a 100 m and a 200 m time. Against the official forecast on the same hours it had 24.6 % lower MAE in a one-year retrospective backtest using measured weather, so it was promoted; rollback was `python -m src.models.registry --promote 1`. Its successor, v3, is the same D+1 model refit on its full training window (§7): 25.2 % lower MAE in a one-year retrospective backtest using measured weather (§7). Both figures are kept here as history: measured weather is information no real forecast has. Replayed with the weather forecast available at each issue, v3's training code gives 22.0 % lower MAE (§11).

**Consequences.** The retraining error trigger is now per horizon — about 1.4× the cross-validated MAPE: 3.5 % for the rolling model, 4.0 % for D+1 — so the harder task does not cause pointless retrains or alerts (the Datadog monitor followed the same limit until §10).

**What the backtest taught.** The model's worst day of the year was 4 June 2026 (10 % vs the official 2 %): Corpus Christi, a public holiday in only some German states, which the model deliberately ignores. The official forecast's worst stretch was 7–12 January 2026 (9–10 %), where the model stayed at 2–6 %. Regional holidays are now on the roadmap.

## 6. Locked dependencies: a new release can no longer change production

**The problem.** Both October CI failures (§2) had the same cause: `pyproject.toml` only gave *ranges* (`pandas>=2.1`), and every job installed fresh, so each run got whatever was newest on PyPI that day. Production on Monday and on Tuesday could run different library versions with no commit in between. Capping pandas and NumPy fixed those two packages, but the project installs about 150 packages in total (MLflow and Evidently alone bring dozens), and any of them could do the same.

**How it was observed.** Not by production: by CI, which also installs fresh and failed first. The drift check had already been silently broken in production (§2).

**The fix.** Two layers, each with one job:
- `pyproject.toml` keeps the **ranges** — what the code is known to work with.
- `requirements/constraints.txt` is the **lock**: the exact version of every package, direct and indirect, generated from those ranges by `uv` (`make lock`). It is *universal* — one file for Python 3.11+ on Linux, macOS and Windows, with a separate pin where a package differs by Python version.

The cloud jobs (lean ingest and full), CI, and `make setup` all run `pip install … -c requirements/constraints.txt`, so CI tests exactly the versions the jobs run. Two installs have a file of their own, with the same versions (since December 2026):
- **The Docker image** installs `requirements/runtime.txt`, then runs `pip install --no-deps . && pip check`. This second lock leaves out the development tools (pytest, ruff), and `make lock` writes both. Before, the image had them too.
- **The public dashboard** installs `dashboard/requirements.txt`, because Streamlit Cloud reads the file next to the app. Before, this file had ranges. Now it pins the nine packages it names, and its line `-c ../requirements/constraints.txt` gives the packages those install in turn, for example pyarrow, their locked versions too.

Offline tests (`tests/test_lock.py`) fail if a dependency is added to `pyproject.toml` without re-locking, if a bound changes so that a pinned version no longer satisfies it, or if one of the two files does not agree with the lock.

**The trade-off.** Upgrades no longer arrive by themselves, so they are now a deliberate step: `make lock-upgrade`, run the tests, push, and let CI confirm — one reviewed commit, easy to revert ([operations.md](operations.md)). The dashboard's versions are copied by hand; the test names the ones that differ.

## 7. Refitting after early stopping (measured)

**The problem.** Early stopping held out the most recent 10 % of the training window — about 6–7 months of data — only to pick the number of trees. The model that was kept had been trained without it, so the months closest to what it forecasts never reached the model.

**The change.** The tail still picks the number of trees; the model is then refit on every row with that number. CV folds, the backtest, the challenger and the final model all use the same procedure, so every reported number describes how the deployed model is trained.

**How it was evaluated.** Changing how the model is trained changes every number above, so it was measured before it was merged: two *evaluate-only* bootstraps on the same data, one from `main` (A, no refit) and one from the branch (B, refit). Both selected the same number of trees (`best_iteration` 587), confirming they saw the same data.

| | A: no refit | B: refit |
|---|---:|---:|
| CV mean MAE (12 folds) | 1,522 MW | 1,499 MW (−1.5 %) |
| CV mean MAPE | 2.89 % | 2.84 % |
| Backtest MAE (official: 2,025 MW in both runs) | 1,538 MW | 1,515 MW |
| Backtest: lower MAE than the official forecast | 24.0 % | 25.2 % |
| Backtest: days with lower daily MAE (of 366 UTC days) | 252 | 255 |

B was better on 9 of the 12 paired folds, and the gains were largest in the most recent folds (fold 11: −90 MW) — where the refit adds the data closest to the validation month.

The 1,499 MW is run B's; v3's own training run ([results.md](results.md): 1,496 MW, `best_iteration` 595) came a few hours later with slightly more data.

**The decision.** Merged and promoted. The gain is modest, and on its own not conclusive: a one-sided sign test on the 12 folds gives p ≈ 0.07. But cross-validation and the full-year backtest agree on its direction and size.

**The record.** MLflow runs: A `17229c7a7dbb4edda01cd328457b7c64`, B `c3bf57f0f56148a9a188e2a66b88d9c8`. The backtest numbers are recorded only in this section: the backtest is printed to the GitHub Actions log, and those logs expire. The procedure for the next change of this kind is in [operations.md](operations.md) (*Evaluate a model-code change against production*).

## 8. Leftover TimescaleDB hypertables, converted to plain tables

**What was found.** On 2 Nov 2026, the first `alembic check` against production reported four indexes no code declared: `<table>_timestamp_utc_idx` on `timestamp_utc DESC`, one per time-series table. They came from TimescaleDB. `init_db` made the four tables hypertables when the extension was available, until commit c7e7058 (1 Oct 2026) removed that setup without converting the tables back. Production kept 297/297/297/7 chunks (weekly, since March 2021), plus indexes that duplicate the primary keys. The baseline migration (`0001`) recorded them as they were.

**The fix (revision `0002`).** Each hypertable is copied into a plain table, which then replaces it. One transaction does it all:
- the tables are locked against writes, while reads continue;
- any row-count difference aborts the conversion;
- the grants are copied, so the dashboard's read-only role keeps working;
- each primary key is restored under its usual name.

The duplicate indexes are dropped. Dropping ~900 chunks in one transaction can exceed the Postgres lock table, so a one-transaction-per-table fallback is built in (`-x per_table=true`). The conversion was rehearsed on a Neon branch with a compute the size of production's before it ran on `main`. Runbook: [operations.md](operations.md) (*Convert the leftover hypertables*).

| Rehearsal (`rehearse-0002`) | |
|---|---|
| `max_locks_per_transaction` / `max_connections` | 64 / 901 |
| Locks held by the conversion before commit | 13,651 |
| Upgrade duration | 27.5 s |
| Rows: `load_actual` / `load_forecast_official` / `weather_hourly` / `load_forecast_model` | 49,758 / 49,775 / 249,120 / 1,163 |
| Mode used | one transaction |

## 9. Every issued forecast kept; only on-time forecasts scored

**The problem.** The live record could not be audited "as of issue time". Three histories were overwritten:
- `load_forecast_model` was keyed by hour and model version, so a re-issue replaced the earlier issue of the same hours;
- `load_forecast_official` keeps one value per hour, so revisions of the official forecast were invisible;
- the weather a forecast used lived only in `weather_hourly`, where the archive later overwrites forecast values.

Scoring also took the latest issue of each hour, even one made after the hour had started (§1, problem 2).

**The fix (revision `0003`).**
- `load_forecast_model` has `issued_at` in its primary key, so a re-issue adds rows. Each row also stores the model's `horizon`, filled in for past forecasts from the model exports. A check refuses the migration, before any change, if a version has no export.
- `load_forecast_official_revision` keeps every value the official forecast has had. It started as a copy of the official forecast table; each ingest adds only the hours whose value is new or changed. That copy is a snapshot of the values held at the upgrade, stamped with when each row was last written rather than when the value was first seen, and earlier revisions were never kept: the revision history is complete only from the upgrade onward.
- `load_forecast_model_weather` keeps the per-city weather each stored forecast used, written in the same transaction as the forecast.

**The scoring rule.** Each horizon has an issue deadline. For D+1 it is 12:00 Berlin on the day before the target day, when the day-ahead auction closes: 11:00 UTC in winter, 10:00 UTC in summer, the same for every hour of a 23- or 25-hour clock-change day. For the rolling horizons it is the target hour itself. Either way, an hour that has already started when the forecast is issued counts as late. An hour is scored with the latest issue made by its deadline; a late issue is stored, shown while it is the newest one, and never scored. Each window also reports its hours as on time, late (only late issues) or missing (no issue). The on-time share is in the performance report, the monitoring events, the dashboard and Datadog (`forecast.on_time_pct`), and the forecast job reports its margin to the deadline (`forecast.deadline_margin_hours`).

One consequence for the record before the fix: where a later issue had overwritten an earlier one, only the later one survives. For the first champion (v1), whose deadline is the target hour, some of those hours were issued after the hour started. They now count as late and leave the live score.

The migration was rehearsed on a Neon branch before it ran on `main`, including a real ingest and a real forecast on the branch. Runbook: [operations.md](operations.md) (*Keep every issued forecast*).

| Rehearsal (`rehearse-0003`) | |
|---|---|
| Upgrade duration | 19.2 s |
| `load_forecast_model` rows / issues per version, with backfilled horizon | 1,163: v1 1,067 (`day_ahead`), v2 48 and v3 48 (`d_plus_1`) |
| `load_forecast_official_revision` seeded (= `load_forecast_official`) | 49,799 rows |
| Real ingest on the branch: official hours new or changed | 0 (branch minutes old) |
| `batch_forecast --dry-run`: target window, deadline margin | 2026-11-03 23:00 → 2026-11-04 22:00 UTC, +1.0 h |
| Real forecast on the branch: new issue's rows / weather inputs; earlier issue kept | 24 / 120 (5 cities × 24 h); yes, production's 05:42 issue unchanged |
| Downgrade → upgrade: `load_forecast_model` rows | 1,187 → 1,163 (24 replaced rows deleted) → 1,163 → `alembic check` clean |
| On-time share, 7 d / 30 d; hours now late | 86 % / 92 %; 23 late (7 d), 56 late + 3 missing (30 d) |
| Database size before the upgrade | 76 MB |

## 10. A hard week is not decay: the error trigger now checks the official forecast

**The problem.** On 6 November 2026 a cold snap took the D+1 champion's 7-day MAPE to about 3.85 % (Datadog warning at 3.7 %), while the official forecast scored about 5.4 % on the same hours. A fixed limit would keep alerting all winter on weather, not on model decay.

**The fix.** The error trigger now also requires the official forecast to be no worse than the model on the same hours: it fires only when the champion's 7-day MAPE is over its limit and the official forecast's MAPE is at or below the model's. A broken model in a week that is hard for both still fires above twice the limit. Datadog monitor 4 relays `trigger.fired{trigger:error}` instead of repeating the threshold, so the alert and the retrain decision cannot disagree.

## 11. The fair backtest: each issue replayed with the weather it had

**Why.** The one-year backtest behind the earlier headline (25.2 % lower MAE, §7) predicted its holdout from `weather_hourly`. There, Open-Meteo's archive replaces forecast values with reanalysis: measured weather. The official forecast, and our live one, only ever have weather *forecasts*. So the backtest gave the model information neither of them had, and the README could only say that the live gap was "expected to be smaller".

**Method** (`src/monitoring/fair_backtest.py`; the evaluate-only `bootstrap` runs it for `d_plus_1`):
- **The issue.** The backtest replays the forecast at 05:40 UTC on the day before the Berlin target day, when the external scheduler first starts the forecast job. Real issues land a minute or two later (a retry, two or four hours later), so this is the stricter bound. All 23, 24 or 25 hours of a target day share it.
- **The weather.** For every hour t, Open-Meteo's Previous Runs API keeps the value from the newest model run started at or before t − N × 24 h (`<variable>_previous_dayN`; checked against single ICON runs).
  - **Publication delay.** A run is taken to be public 6 h after it starts. Open-Meteo gives 4–6 h for global models and 1–3 h for regional ones, and the default model mix the live job reads blends both.
  - **Headline.** `_previous_day1` where it was public by the issue, otherwise `_previous_day2`. In practice that is day1 for only the first hour or two of the target day: 6.6 % of the hours.
  - **Sensitivity row.** `_previous_day2` for every hour. It needs no assumption about the delay: it holds for any delay under 7 h 40 min.
  - **Guard and parity.** The code refuses any value that was not public by its issue. Cities, variables, national averaging and model mix are the live job's.
- **The model.** It is trained once, with the champion's training code, on everything up to a year before the latest actual, with the archive weather the live model also trains on. For the scored hours only the five weather columns are replaced. The calendar is known in advance, and the load lags (48 h and older) are hours that had been published by the issue. Their *values* were the ones stored on the day of the run, which for most of the year are SMARD's later corrections (limit 4 below). Since December 2026 the backtest takes each hour's early value instead (§15).
- **No leakage of load.** A target day is scored only if the last training hour was published by its issue (2 h after its timestamp), so the model never trains on an hour published after an issue it is scored on. Its last few training days do carry archive weather that the live job would still have held as forecasts: about 5 of some 1,700 training days, and none of it about a scored hour.
- **The same hours for every row.** An hour counts if it has an official forecast (from SMARD, so no ENTSO-E token is needed) and complete archived weather for both variants. The measured-weather row is scored on exactly those hours, with `weather_hourly`: reanalysis, except for about the last week before the run (1–6 Nov 2026), which the lagging archive has not reached and which still holds short-lead forecasts.
- **Uncertainty.** Hourly errors are not independent: the hours of a target day share one issue and one weather run, and weather-forecast errors come in spells of several days.
  - **The interval.** The 95 % interval comes from a block bootstrap on the paired hourly errors: non-overlapping blocks of 7 whole target days, 10,000 resamples, seed 0, percentile interval. A week holds each weekday once, and a year still gives 52 blocks.
  - **Why blocks.** The daily loss difference has a lag-1 autocorrelation of +0.34 (lags 2–6 between −0.01 and +0.07, and +0.10 at 7 days), and 1-day blocks would give the narrower interval [+17.1, +26.6] %.
  - **Too few blocks.** Below 10 blocks the code gives no verdict.
- **Outages.** The measured-weather row is printed before the archived forecasts are fetched. If Open-Meteo is down, the step fails, but that row is already in the log.

**Result of run #7** (7 November 2026). One model with v3's 19 inputs, trained on data up to 6 November 2025. Target days 8 November 2025 to 6 November 2026, 8,735 hours. The headline today is a newer run with the inputs of §16: [results.md](results.md#3-one-year-backtest).

| Weather the model was given | MAE (MW) | MAPE (%) | MAE lower than official | 95 % interval | Days won, of 364 |
|---|---:|---:|---:|---:|---:|
| The forecast available that morning (headline) | 1,590 | 2.99 | 22.0 % | 15.9 to 27.8 % | 242 |
| The two-day-old forecast for every hour (check) | 1,592 | 3.00 | 21.9 % | 15.9 to 27.7 % | 238 |
| Measured weather (not possible live) | 1,540 | 2.92 | 24.5 % | 18.4 to 30.2 % | 254 |
| Official forecast | 2,039 | 3.84 | | | |

- With the weather forecast available at the issue, the model had 22.0 % lower MAE than the official forecast, 95 % CI [+15.9, +27.8] % (448 MW lower, [+308, +600] MW). With measured weather on the same hours it had 24.5 % lower MAE, [+18.4, +30.2] %.
- Measured weather was worth 2.5 points (50 MW).
- The two issue-time variants differ by 0.1 points (1,590 vs 1,592 MW), so the result does not depend on the publication-delay assumption.
- The worst day was Corpus Christi (4 June 2026): 10 % error against 2 % for the official forecast.

**What changed in the claim.**

| | Before | Run #7 |
|---|---|---|
| Headline | 25.2 % lower MAE, with measured weather, no interval | 22.0 % lower MAE with the weather forecast available at the issue, 95 % CI [+15.9, +27.8] % |
| What the number is | optimistic: "the live gap is expected to be smaller" | one replayed year with issue-time weather. The replayed forecasts are about a day older than live's, and measured weather (24.5 %) shows the most that better weather could add. Live also differs by retraining and by its load inputs (limit 4), so 22.0 % is not a lower bound for the live result |
| Days won | 255 of 366 UTC days | 242 of 364 Berlin target days (the unit of an issue) |

Four limits remain (the numbers are run #7's):
1. **The replayed weather is staler than the live job's.** The live job reads the run of 00 or 03 UTC on the issue day. Previous Runs keeps each hour only at leads just over 24 h and 48 h, so that run cannot be replayed, and the replay reads runs about a day older.
   - Open-Meteo's Single Runs API serves exact runs, but its archive starts on 2 April 2026.
   - Once it covers a full year, it can replay the exact run the live job read and measure what this staleness costs. That is not built yet.
2. **The official forecast as stored, not as published.** It is scored at its latest stored value. Its revisions are kept only since revision `0003` (4 Nov 2026, §9), so the past year cannot be replayed as published by its deadline; only the model side is replayed as of the issue.
3. **One window, one model trained a year before the window ends.**
   - The weather bracket holds for the year, not month by month: in August and October 2026 issue-time weather scored better than measured weather, which is noise around a small gap.
   - In its oldest week, 1–6 Nov 2026, during the cold snap of §10, the model with issue-time weather loses: 2,704 MW against 2,578 MW.
4. **The load inputs are corrected values.** SMARD publishes a first value for each hour and replaces the whole month with corrected values about ten weeks after it ends. The history was loaded on 17 September 2026, so up to June 2026 (65 % of run #7's hours) it holds corrected values, both as model inputs and as the load to predict. A live forecast only has the first values. The size of the effect: [results.md](results.md), section 3. A new run uses the early values from July 2026 on (§15); for the months before, only the corrected ones exist.

**The record.**
- **Run:** `bootstrap` run #7, evaluate-only (`skip_backfill`, horizon `d_plus_1`, `promote` off), from branch `fair-backtest` at commit `0f16526`, on 7 Nov 2026. The latest actual was 6 Nov 2026 21:00 UTC. https://github.com/laabidi-ahmed-ai/germany-electricity-load-forecasting-mlops/actions/runs/42314970853
- **Where the numbers live:** in this section, because Actions logs expire. The newer runs are in §16 and in [results.md](results.md).
- **To re-run it:** [operations.md](operations.md) (*Run the fair backtest*).

## 12. The promotion policy: a CV gate, a cooldown, and a check on the live record

**The problem.** Until November 2026 a fired trigger trained a challenger and promoted it if its MAE on the holdout (the data after the champion's training window, at most 14 days) was at least 3 % lower than the champion's. Three weaknesses:
- the cross-validation of the challenger's recipe was computed and logged, but gated nothing: a recipe that loses to "same hour last week" over the last year could still be promoted on two good weeks;
- a rejected challenger was retried every day while the trigger kept firing (§3: five "kept" in a week);
- the promoted model is not the model that was evaluated (below), and nothing undid a promotion that turned out worse live.

**Rule 1: the CV gate.** A challenger that passes the margin is promoted only if the expanding-window cross-validation of its training recipe, on all data, beats every seasonal-naive baseline on mean MAE (for D+1: "same hour 2 days ago" and "same hour last week"). It is the bar the first champion had to clear. If not, the decision is `kept`, and the reason names the baseline it lost to, with both MAEs. A dry run now evaluates this gate too, so "promoted (dry-run)" means what a real run would do; it takes a few minutes longer.

**Rule 2: the cooldown.** After a real rejection (`kept`, by the margin or by the CV gate), no new challenger is trained for 7 UTC calendar days. A fired trigger in that time still scores the champion, runs the drift check and records the pass, with decision `cooldown` and the trigger reasons.
- **Why.** Each daily retry compares an almost identical candidate with the same champion on a holdout that has moved by one day out of 14. That is not new evidence, only another draw of the same noise. With enough draws, one passes the 3 % margin by luck: the multiple-testing problem. The cooldown bounds the looks to about one a week, and each new look has at least 7 new days in its holdout.
- **What it does not do.** It does not make the looks independent, and it does not give the margin a fixed false-promotion rate. It reduces how often the coin is tossed.
- **Calendar days**, not 7 × 24 h: the daily pass starts at a slightly different time each day, and a pass a few minutes earlier than the rejecting one would otherwise be held a day longer.
- **What starts it.** A real rejection, or a rollback (rule 3). A `skipped` comparison compared nothing, and a dry run's decision (`kept (dry-run)`) never changes what later passes do.
- **Only for the champion it was decided against.** A rejection says "this champion is not beaten by this recipe on this data", nothing about another champion. It counts only if it was decided against the version that serves now, and that version has not been promoted since. So any promotion — automatic, forced, or by hand through `bootstrap` or `registry --promote`, including a version promoted back — ends a running cooldown.
- **`force`.** A manual run with mode `force` bypasses the cooldown: a human asked for the comparison. The bypass is logged, stored with the pass and shown on the dashboard.

**What the holdout cannot judge.** The holdout judges a candidate trained *before* the holdout. If it wins, the same recipe is refit on everything, holdout included, and that refit is what serves. The holdout cannot judge it: the refit has seen those hours. The cross-validation describes the recipe over the last year, not the refit either. So neither gate is an out-of-sample test of the promoted model. Its first out-of-sample evidence is its own live record. Rule 3 checks that record.

**Rule 3: the post-promotion check, with one automatic rollback** (`src/monitoring/promotion.py`).
- **Which promotions.** Only those made by the retrain loop, forced ones included, and each once. A champion promoted by hand (`bootstrap`, `registry --promote`) is never checked: it is a human decision made on more evidence than a week (the CV and the one-year fair backtest), it is how a horizon or the training code changes, and it is how a rollback is undone. The job must never fight the operator.
- **Which hours.** The new champion's scored hours, by the rule of the live record (§9): the latest issue made by its deadline, with an actual and an official forecast. The check waits for its first 7 complete Berlin target days, so the verdict comes about 9 days after a promotion. A day is complete when it is over and at least 90 % of its 23, 24 or 25 hours are scored; a day with late or missing forecasts is skipped, not counted, so the verdict always rests on about 7 × 24 hours. Only issues made after the promotion count, and the wait is measured from it (the promotion time recorded with the model export).
- **Both champions are replayed.** The previous champion issued no forecasts after it was demoted, so its forecasts must be replayed. It is loaded from the database export (MLflow's model files do not survive the runner). For each issue of the new champion, the features are rebuilt from what that issue read: the per-city weather stored with the issue (§9), the load stamped at or before the issue time, and the calendar. The new champion is replayed from the same rebuilt features, and the verdict compares the two replays. Both models see the same inputs on the same hours; only the model differs. The new champion's live forecasts are not what is judged (next point).
- **No leakage.**
  1. A feature the horizon allows uses load at least 48 h old (D+1), so every lag is stamped before the issue. Usually the load of that hour was known then. The exception is a day forecast with estimated load: there the replay reads the real load, which came only after the issue. It is the same for both models and is used only to compare them (§17).
  2. The replay cuts load at the issue time anyway. A lag that would need later load is missing, and the hour is dropped, never filled.
  3. Weather comes only from the issue's own stored rows, never from `weather_hourly`, where the archive has since replaced the forecasts.
  4. Both models' training windows must end before the first scored hour, or the comparison is refused.
  5. The actuals of the scored hours are used for scoring only.
- **Why the live forecasts are not compared, and parity is not a gate.** `load_actual` keeps one value per hour. The hourly re-ingest overwrites it in place and stamps `ingested_at` again, and SMARD revises recent values. So the replay reads today's value of each load lag, not the value the issue read. Before revision `0004` the older value was not kept, so for those issues it cannot be recovered. Since then it can be rebuilt (§15), but the replay does not do that yet.
  - **What the rehearsal found.** The first version of the check compared the new champion's *live* forecasts with the previous champion's replay. It required the new champion's replay to match its stored forecast within 1 MW ("parity"), and there was no verdict if more than 10 % of the hours did not match. On the Neon rehearsal (record below), comparing v3 with v2 over the 7 complete target days of the issues from 5 to 11 Nov 2026, only 103 of 168 hours matched. The largest difference was 2,278 MW, so the result was `inconclusive`. Hours that did not match, per issue: 5 Nov 4, 6 Nov 16 (largest 2,278 MW), 7 Nov 15 (2,242 MW), 8 Nov 6, 9 Nov 10, 10 Nov 13 (1,770 MW), 11 Nov 1 (6.8 MW). The two later issues, outside the 7 days, had 2 each (the 13 Nov issue had 15 of its hours scored so far). The mismatches were spread over the hours of the day, mostly 06–14 UTC. No hour lacked its stored weather or a load lag, and `load_actual` had no gaps. The lags, about 2 days old at each issue, had been revised after it. On the 103 matching hours, v3 had an MAE of 1,194 MW, v2 1,144 MW and the official forecast 2,814 MW (−4.4 % for v3).
  - **So parity cannot be a gate.** Comparing live forecasts with a replay compares two models on different inputs. Dropping the hours that do not match left 61 % of them here, and the hours left are the ones SMARD happened not to revise.
  - **What is compared instead.** Both champions are replayed from the same rebuilt inputs, on the new champion's scored hours, with the same selection of hours and the same 90 % full-day rule. Only hours that cannot be rebuilt are left out: no weather stored with the issue, or a load lag missing. If more than 10 % of the hours are left out, there is no verdict.
  - **Why this is the right comparison.** It compares the models and nothing else. It is also how the margin replay below sized the 5 %: two models scored on the same stored inputs. Both models read the same values, revised or not.
  - **Parity stays in the report, as information.** The report gives the hours the new champion's replay matches its stored forecast within 1 MW, the largest difference, and the new champion's live MAE next to its replayed MAE on the same hours, so the effect of the revisions is visible.
- **The rule.** If the new champion's replayed MAE is more than 5 % above the previous one's on those hours, the previous champion is promoted back through the usual registry path (MLflow alias first, database pointer last), inside the daily monitor-retrain job, which shares the `promotion` concurrency group with `bootstrap`. Otherwise the promotion is `confirmed`. Either way one `post_promotion` event closes the check.
- **No flapping.** One verdict per promotion. A rollback starts the cooldown for the champion it restored, and the pass that rolls back trains no challenger, even when forced, and even if its verdict could not be written (the job then fails, and the next pass records the missing `rolled_back` verdict, marked as recovered and dated at the rollback, so the record and the cooldown are right). While a check is pending no new challenger is trained either (`force` bypasses that), so there is never more than one unverified champion. A rolled-back version promoted again by hand is left alone.
- **On doubt, nothing moves.** The check closes as `inconclusive`, with the champion kept, when the two models have different horizons (a deliberate horizon change, like v1 → v2, is never rolled back), when the previous champion's export has been pruned or is corrupt, when more than 10 % of the hours cannot be rebuilt, or when 7 complete days have not accumulated within 21 days. Any other failure to load or replay the previous champion fails the job and is retried the next day; after 21 days it closes the check as `inconclusive`, so a broken export cannot hold retraining for ever. The reason then gives only the error's class name, because the public dashboard shows it and a database error can name the server. The job's log has the full error.
- **Dry run and check-only** report the verdict and change nothing: no pointer, no alias, no event, no cooldown.

**What 7 days and 5 % can and cannot claim.** Seven target days hold each weekday once, and they are the block the fair backtest treats as one unit, because daily errors are correlated (§11). One block gives no interval, so there is no significance test here and none is claimed. The margin is a practical threshold for "clearly worse". It is above the 3 % promotion margin because a false rollback throws away a model that passed two gates.

It was sized with a replay (`python -m src.monitoring.margin_replay`): at 26 cut points, 14 days apart, from 18 Nov 2025 to 3 Nov 2026, a model trained up to the cut was compared with one trained 28 days less, on the 7 days after the cut, with the champion's D+1 training code.

| Newer model's MAE vs the older one's, one week | |
|---|---|
| Median | −0.0 % |
| Range | −12.3 % (better) to +4.9 % (worse) |
| Standard deviation | 5.7 points |
| Worse by more than 3 % | 5 of 26 weeks |
| Worse by more than 5 % | 0 of 26 weeks |
| Worse by more than 8 % | 0 of 26 weeks |

So a 3 % margin would have rolled back about one honest retrain in five, and 5 % none. The reading has limits:
- 5 % is outside what the replay saw, but only just: the worst week was +4.9 %, and four more lay between +3.8 and +4.7 %. Zero of 26 does not mean never.
- The 26 cut points share training data, so they are not independent draws.
- The newer model in the replay is not selected. A real promotion has also passed the holdout margin and the CV gate, which pushes the replay towards overstating how often a real one would be rolled back.
- But the replay measures a quieter statistic than the live check. It scores full weeks of 168 consecutive UTC hours, with the stored weather (mostly measured). The live check scores Berlin target days with the weather forecast each issue read, and may leave out up to 10 % of the hours. Forecast weather and fewer hours both add noise the replay never saw. So the live false-rollback rate can be higher than the replay's 0 of 26, and the two effects do not cancel in any known proportion.
- Run on a local copy of the data on 11 Nov 2026 (actuals to 10 Nov 07:00 UTC).

The margin stays at 5 %. A false rollback is cheap: it keeps a champion that already served, and one command undoes it. It will be revisited after the first real verdicts, which the check records with the numbers behind them.

**The rehearsal on a Neon branch (14 Nov 2026).** The check and the rollback were rehearsed on `rehearse-rollback`, a branch of production, before the change was merged. Runbook: [operations.md](operations.md) (*Rehearsal on a Neon branch*).
- **The setup.** v3 was promoted by hand, so the check does not apply to it. On the branch only, a fabricated automatic promotion v2 → v3 was recorded at 2026-11-05 05:41:21Z, one minute before the first issue with stored weather (05:42:21Z), and v3's `promoted_at` was set to the same time.
- **The rollback passes.** They ran with a margin of −100 %, so the write path runs whatever the numbers say.

| Rehearsal (`rehearse-rollback`) | |
|---|---|
| Step 4, first run: v3's live forecasts vs v2's replay, parity as a gate | 7 of 7 days, 168 hours; parity 103 of 168 within 1 MW (largest difference 2,277.7 MW) → `inconclusive`. Cause: SMARD revisions overwrite `load_actual` in place. This led to the change above: both champions replayed |
| Step 4 after that change (report only) | 7 of 7 days, 168 hours, none left out. v3 MAE 1,329 MW vs v2 1,194 MW, both replayed: −11.3 %, so `roll_back` at the 5 % margin. Official forecast: 3,011 MW. v3's live MAE 1,540 MW vs replayed 1,329 MW; parity 103 of 168 (information only) |
| Step 6, first attempt | Two faults, both fixed before the run below. (1) The check crashed in MLflow's input-schema check: the NaN rows of issues without stored weather turned the integer calendar columns into float64; the replayed rows now keep the feature code's dtypes. (2) It reached days without stored weather, because it starts at `promoted_at`; runbook step 5 now moves v3's `promoted_at` |
| Step 6: dry run, then the real pass | Dry run: `ROLLED_BACK (REPORT ONLY)`, champion unchanged. Real pass: `ROLLED_BACK`; alias `champion` → 2, v2 is the champion in `model_artifacts`, tag `post_promotion = rolled_back` on v3, exactly one `post_promotion` event |
| Step 7: the real pass again | `NOT_APPLICABLE` (the verdict is already recorded); still v2 |
| Step 8: `registry --promote 3`, then a check-only pass | v3 is the champion, alias 3; the check says `NOT_APPLICABLE` (the latest automatic promotion already has its verdict) |
| Step 9: production (branch `production`) | Unchanged: v3 is the champion, `promoted_at` 2026-11-02 10:45:15.800182Z, alias 3, 0 `post_promotion` events, 0 rehearsal rows |

**What the −11.3 % does and does not say.**
- On this week, v3 replayed is 11.3 % worse than v2 replayed, beyond the margin replay's worst week (+4.9 %). Had v3 been promoted automatically, the check would have rolled it back.
- But v2 → v3 is not what the margin replay models: the same recipe trained on 28 more days. v3 is v2's recipe with the refit of §7, and their training windows end 19 hours apart (CV MAPE 2.84 % for v3, 2.87 % for v2). So this week neither confirms nor refutes how the 5 % was sized.
- It is also one week: one block, with no interval (above).
- v3 was promoted by hand, so in production the check does not apply to it and nothing changes. A longer read-only comparison of the two over 21 days was planned for late November. It was not made, and v4 serves now (§16). So how the two compare over more than one week is not known.

**What is not covered.**
- Between a promotion and its verdict, about 9 days, a clearly broken champion is not rolled back automatically. The error trigger and its Datadog monitor tell a human, and the manual rollback is one command ([operations.md](operations.md)).
- The verdict judges the two models on today's values of the load lags. It does not judge the forecasts the new champion actually served. When SMARD revises those lags, the two can differ: by up to 2,278 MW in one hour in the rehearsal above. The report shows by how much.
- **Only promotions whose window has stored weather.** Issues before 5 Nov 2026 stored no weather (revision `0003`, §9) and cannot be replayed. A promotion can be checked only if its whole check window, the issues after it, has stored weather. Every automatic promotion from 5 Nov 2026 on meets that. A window that reached earlier issues would lose each such issue's day and close as `inconclusive` once more than 10 % of the hours are left out. This is why the rehearsal moves v3's promotion time to 5 Nov ([operations.md](operations.md), step 5).
- **To do: replay each issue with the load it read**, as it already is with the weather it read (§9). Then the live forecasts can be judged directly. Since revision `0004` this needs no new table: for each hour, it is the newest value in `load_actual_revision` with `ingested_at` up to the issue's `issued_at` (§15). The replay still reads `load_actual`.

**Where to see it.**
- The `monitoring_events` table and the dashboard's retraining timeline: `cooldown`, `kept`, `kept (dry-run)` on a pass; `confirmed`, `rolled_back`, `inconclusive` as events of their own kind, `post_promotion`. The new kind and decisions are free text that fits the existing columns, so there was no schema change.
- MLflow: tags `cv_gate`, `cooldown` and `post_promotion` on each pass, and a `post_promotion` tag on the model version that was judged.
- Datadog: `retrain.cv_gate_failed`, `retrain.cooldown`, `retrain.rolled_back` and `post_promotion.pending`, sent on every pass as 0 or 1, so a monitor on any of them recovers on the next pass. One monitor was added, "Champion rolled back" (§4).
- Any two exported versions of one horizon can be compared by hand, without writing anything: `python -m src.monitoring.promotion --version <new> --previous <old>`.

## 13. The API follows champion changes

**The problem.** The API loaded the champion once, at startup. After a promotion or a rollback it kept serving the old model until someone restarted it. `/forecast/latest` described the stored forecast with the loaded model's horizon and features, even when an older model had issued it. `/health` always said `ok`, even when the data had stopped arriving.

**What was built** (`src/serving/api.py`).
- **The API follows the champion pointer.** At most once every 60 s, a request reads the data ages and the champion pointer (version and bundle SHA-256) in one query, `db.serving_status`. If the pointer has moved, a background thread loads the new champion. A promotion, a rollback and a re-export under the same version number are all handled the same way. Meanwhile every request keeps serving the old model. The reload lock never blocks a request. The new model is swapped in as one immutable object, so no request mixes one model's version with another's predictions.
- **A failed reload keeps the old model**, and `/health` shows it. A corrupt bundle is never retried: the same bytes will never load. Any other failure is retried after 10 min, because each try downloads the bundle.
- **`/forecast/latest` describes the model that issued the forecast.** Name, version and horizon come from the stored rows. The features come from that version's export. They are `null` once the export has been pruned (the last 5 are kept), rather than borrowed from the loaded model. `alias` is `champion` only if that version is the champion now.
- **`/health` reports `ok` or `degraded`, with short reasons:**

  | Reason | When |
  |---|---|
  | `latest actual older than 6 h` / `no actual load stored` | Ingest runs hourly and SMARD publishes about 1–2 h late, so a normal age is under 3 h |
  | `latest forecast older than 25 h` / `no forecast issued yet` | The same threshold as the Datadog monitor "No forecast today" (§4), so "stale" means the same everywhere |
  | `no champion in database` | The pointer is gone; the API keeps serving what it has |
  | `champion reload failed (<error class>)` / `champion reload in progress` | The loaded model is not the database champion |
  | `serving an older champion` | The loaded model is not the database champion and no reload is running, for example because the champion moved again during a reload. The next status check starts one |
  | `status check in progress` | No status has been read yet: right after startup, another request is still running the first query |
  | `database unreachable` | The status query failed. The connection timeout is 3 s, so a slow database wake-up answers within the Docker healthcheck's 5 s |

  The reasons are fixed labels. `/health` is public, and database errors can carry host and connection details, so the full error goes only to the log. The status is cached with the same 60 s TTL, so a Docker probe every 30 s costs at most one query a minute.
- **`degraded` still returns HTTP 200.** Stale data is not a dead process. The image's healthcheck runs `curl -f`, so an error status would mark a working container unhealthy, and anything that restarts unhealthy containers would restart it. A restart does not bring fresh data. Read `status` and `reasons` instead.

**What is not covered.**
- A new champion is served up to 60 s after the promotion, plus the time it takes to load.
- `/forecast` and `/forecast/latest` still fail with an error when the database is down. Only `/health` turns that into a label.
- The 3 s timeout covers opening a connection, not a slow query on a connection that is already open.

## 14. Data quality: weather checks, a daily gap scan, weather fetch errors as warnings

**The problems.**
- Weather was barely checked before it was stored: only "not empty, unique, temperature between −40 and 50 °C". A city answered under another name, a variable Open-Meteo stopped sending, or a radiation value in the wrong unit would all have been stored.
- At serving time, `ensure_weather` counted rows per target hour. Five rows counted as complete even if one city was missing and another was there twice under a new name, or if the values were empty.
- Holes older than the overlap window (48 h for load, 7 days for weather) were never repaired: no normal run re-reads them.
- A single archive error (HTTP 500 on 18 Nov, 429 on 20 Nov, §2) turned the ingest red, although the next run refilled the data.
- SMARD's weekly files were assumed to be 168 h long. The autumn DST week is 169 h, so a fetch that started in its last hour skipped that file and lost the hour.

**What was built.**
- **Weather validation** (`validate_weather`). Every batch is checked before it is written:
  - the city names must be exactly the expected ones;
  - per variable, at most 10 % may be missing, counted on the grid of every hour from the batch's first to its last × every city, where a missing row counts as missing (any missing value is a warning);
  - every value must be in a plausible range: temperature −40…50 °C, wind 0…200 km/h, shortwave radiation 0…1200 W/m², cloud cover and humidity 0…100 % (up to 3 rows outside it are left out, see *Single bad rows* below);
  - a weather forecast must reach the last hour of tomorrow (Berlin time), which is what the D+1 forecast needs. A shorter answer is stale or cut off.

  Any other failed check, or more than 3 bad rows, writes nothing, and the step stays red: it means the provider changed something.
- **Serving checks identities, not counts.** A target hour has usable weather only if every expected city has a row there with all five variables filled. Otherwise the forecast is fetched, validated the same way (it must reach the last target hour), and stored. An archive row with a NULL counts as present: a forecast can never replace it, so re-fetching for it would repeat on every request. Weather never stops a forecast. A failed fetch or a refused answer is logged, nothing is written, and the forecast goes on with the stored weather (NaN where missing, which the model handles), as before.
- **A daily gap scan** (`--gap-scan daily`, in the ingest run of the 02:00 UTC hour). One grouped query per table finds the holes older than the overlap in the whole history of actual load, the official forecast and the weather archive. An hour with only a forecast row is an archive hole. The holes are re-fetched through the normal validated steps. The scan has limits:
  - at most 10 windows of at most 6 days per table, newest first, so permanent old holes cannot crowd out newer ones;
  - no new re-fetch after 2 minutes;
  - two short tries per request.

  So its worst case (about 3.7 min, or 4.2 min with the late corrections of §15, which share the 2 minutes) fits in the job's timeout budget with room to spare, and a large backlog, such as the first scan of a history that was never scanned, is worked off over a few nights. It never fails the job: an error in a table's queries or a re-fetch is a warning. A weather re-fetch only warns about missing values (the city set and the ranges still apply), so hours the provider never fills cannot reject the fillable ones in the same window. Holes the provider cannot fill are logged as "still missing after re-fetch" on every scan, and `ingest.gap_hours` reports them: the same non-zero value every day means the provider has no valid value for those hours.
- **Archive errors are warnings while the archive is fresh.** Measured on 21 Nov 2026, archive-api returns rows up to 23:00 UTC of the current day, so the stored archive's normal age is −23 to +1 h. A failed archive *fetch* (an HTTP error, a timeout, a connection error, the retries giving up) is a warning while that age is at most 24 h, which is about one to two days of failed hourly fetches. Anything else stays a failure: an answer of an unexpected shape, a failed validation, a database error, an age above 24 h, or no archive stored. `weather.archive_age_hours` goes to Datadog on every run (optional monitor 8). The 7-day overlap stays: Open-Meteo's docs say its default archive "combines IFS HRES, ERA5 and ERA5-Land", the reanalysis "daily with 5 days delay" ([historical weather API](https://open-meteo.com/en/docs/historical-weather-api)). Recent values may therefore still change. That is our reading of the docs; they do not say so explicitly.
- **Forecast fetch errors too (added after 22 Nov).** A failed weather-*forecast* fetch (both hosts, §2) is a warning while the stored forecast still reaches the end of tomorrow (Berlin), the same hour the validation requires; otherwise it fails, as do a failed validation and other errors. So a green `weather_forecast` step still means the stored forecast reaches the end of tomorrow, which is what the next D+1 forecast needs. `weather.forecast_cover_hours` (hours from now to the newest stored forecast hour, normally 47 to 71) goes to Datadog on every run (optional monitor 9). Archive rows replace forecast rows and reach a few hours ahead (up to 23:00 UTC of the current day), but never past that day, while each fetch stores forecast hours up to 23:00 UTC two days ahead, so the newest forecast row is always the newest forecast fetched.
- **DST-exact SMARD weeks.** A week file now ends where the next local Monday begins: 167, 168 or 169 hours.
- **Single bad rows are left out (added December 2026).** One bad value used to refuse a whole batch (§2, 26 Nov – 15 Dec). In a large batch of load it was the other way round: bad values were stored as long as they were at most 1 % of the hours. Now one rule covers load, official forecast and weather, whatever the size of the batch. Up to 3 rows with a value outside its range (20,000 to 90,000 MW for load and official forecast) are left out, and the rest is checked and stored. With 4 or more, the whole batch is refused. The limit is 3 because the forecast can bridge 3 missing hours of load. A bad row is never stored as 0, as NULL or with a corrected value, so an older good value stays, and later runs read the hour again. The step is a `warning`, the log shows the hour, the city, the variable and the value, and `ingest.dropped_rows` goes to Datadog ([operations.md](operations.md#routine-procedures)).

**What is not covered.**
- A wrong value inside the range still passes, for example 30,000 MW in an hour that really had 60,000. Each value is compared with fixed limits, not with the hours around it.
- A forecast that is stale but long enough (an old model run served again) passes: Open-Meteo's answer does not say which run it is.
- A provider hole stays a hole. Only re-fetching can fill it, and the scan keeps trying.
- A forecast fetch that keeps failing shows only as warnings for up to about two days, until the stored forecast no longer reaches the end of tomorrow. `weather.forecast_cover_hours` and monitor 9 show it earlier.
- "Daily" is best effort. The scan runs in any ingest run that starts in the 02:00 UTC hour. A day without one (a missed trigger, or a run queued past 03:00) skips the scan, and the next day's scan catches up. Two runs in that hour (the external trigger and the backup cron) both scan. The second finds nothing new or retries the same holes. Re-fetches are idempotent upserts and each scan is bounded, so this costs only a few requests.

## 15. Every load value kept

**The problem.** SMARD changes its load values after it has published them, in two ways:
- **The newest hours, for about two days.** SMARD was read twice on 25 December 2026, at 11:48 and at 17:34 UTC. In between, 23 of the newest 24 hours had changed, by up to 151 MW. No older hour since mid-September had. Most single changes are small, but there are many: in five readings between 17:53 and 18:44 UTC that evening, 17 or 18 of the 18 hours since midnight in Berlin had new values three times out of four, by at most 17 MW. The last change comes later: between 26 December 22:17 and 27 December 12:46 UTC, all 17 hours that were 31 to 48 hours old had changed, by up to 21 MW. On the first full day in production, the oldest value that changed was 48.4 hours old.
- **Whole months, about ten weeks after they end** (§11, limit 4). On 25 December 2026, every hour from 1 July to 17 September differed from a copy made on 17 September, by 1,170 to 1,400 MW on average per month. October was not replaced yet. SMARD's week files say when they were made (`meta_data.created`, read on 27 December 2026): all 26 weeks that ended between April and September 2026 were last made on the 10th of the third month after, between 10:01 and 11:06 UTC. July was replaced on 10 October, September on 10 December, so October should follow on 10 January 2027.

`load_actual` has one value per hour, and each new value overwrote the old one. So nobody could tell later which load a forecast had read (§12). And production had the only complete copy of the first values since July 2026: a single backfill would have replaced them.

**The fix (revision `0004`).** A new table, `load_actual_revision`, keeps every value that was read, with the time. The official forecast has had such a history since revision `0003` (§9), and both now go through the same function:
- One transaction writes both tables. `load_actual` gets the newest value. The history gets a row for each hour whose value is new or differs from the last one recorded, however little.
- The hourly run, a backfill, the daily gap scan and the nightly re-read (below) all store the load this way.
- The history started as a copy of `load_actual`. As in §9, that copy is a snapshot: its times say when each row was last written, not when the value was first seen. The history is complete only from the upgrade onward.

**What can be rebuilt now.** The load that a forecast read is, for each hour, the newest value with `ingested_at` up to the forecast's `issued_at`. Two small gaps remain:
- The forecast reads the load shortly before it sets `issued_at` (seconds, or minutes if it first has to fetch missing weather). A value that another job stores in between would count as read.
- A value counts from its `ingested_at`, but other jobs see it only after the commit. On a local SQLite file, that was 5 ms later for an hourly run and 5.8 s later for a full backfill (51,000 hours, measured on 25 December 2026). Over the network to Neon it takes longer; that is not measured. A forecast that reads the load in that moment still gets the older value, but the newer one would count as read.

**The late corrections, read every night (added December 2026).** A normal run re-reads only the last 48 hours of load, so a month that SMARD replaced later kept its first values. Now the run that does the gap scan (§14) also reads the load again from 200 days back up to those 48 hours (step `smard_corrections`).
- **Why 200 days.** The first hours of a month are about 100 days old when SMARD replaces them. The rest is time for a later correction and for nights that fail.
- **In windows of two weeks.** Each one is checked and stored alone, so one bad month does not block the others.
- **Limits.** It shares the 2 minutes of the gap scan, and it can only warn, never turn the job red. What a short night does not reach waits for the next ones. The newest window always comes first, and the others start one further every day, so short nights do not always leave out the same ones. Even with time for only 2 of the 15 windows a night, a corrected month is complete after 15 nights at most.
- **It also finds rare late changes.** A normal run goes back 48 hours from the newest stored hour, so it reads an hour for the last time about 51 hours after it. The rehearsal on Neon (below) found 30 hours of October and November that SMARD had changed after that: 1.5 % of the 2,058 hours from 1 October to 25 December 2026, on six days, the last one on 7 November. Such changes are rare, but they can be large: up to 771 MW on 12 October and 159 MW on 23 October. The nightly step now reads every hour again at about three days, early enough for the early value (below).
- **In Datadog.** `ingest.corrected_hours` is the number of hours that changed, sent also when it is 0. A day without it means that the step did not run through.

**Which value is used where.** `load_actual` now changes months later, so every reader of the load has to say which value it needs:

| Reader | Value | Why |
|---|---|---|
| Live scores (report, dashboard, the hours a promotion check scores) and both backtests, as input and as truth | The **early value**: the last one recorded within 7 days after the hour or, if there is none, the earliest one | A past result must not change months later. A live forecast never has the corrected values either |
| Training, cross-validation, drift check, the forecast, and the replays of §12 | The **newest value**, in `load_actual` | It is the best knowledge of the real load |

- **Why 7 days.** SMARD's two kinds of change lie far apart. Almost every value is final after about two days (the exceptions are the 1.5 % above), and whole months change only about ten weeks after they end. A change after more than 7 days does not count, so the early value of an hour is final after a week.
- **Hours from before the history.** From the time before 26 December 2026, only the value held on that day was kept. From July 2026 on it is a value from before SMARD's correction, so it counts as the early one. Up to June 2026 it is already the corrected one (§11, limit 4).
- **The training rows of the backtests** are early values too, while the live model trains on the newest ones. It makes no measurable difference (below).
- **No fallback.** An hour without a history gets no score, instead of quietly taking the value from `load_actual`. In production every hour has one.

**What the corrections do to the numbers.** Measured on 26 December 2026 and again on the 27th, on a local copy that has the early values of 1 July to 15 September 2026:
- **A backtest would look better without a better model.** One model, trained on the data up to 24 December 2025 and scored on the 8,760 hours after it, with measured weather: 26.3 % lower MAE than the official forecast with the early values, 28.4 % with the corrected ones.
- **For the training they make no measurable difference.** The live recipe was trained up to five dates between 30 September and 25 November 2026 and tested on the next 28 days (the test periods overlap), with three random seeds each. With the corrected values the error changed on average by −0.2, −0.7, −0.7, 0.0 and 0.0 %, while two seeds on the same data differ by 1.1 to 4.5 %.

**What is not done yet.** The early value is not always the one a forecast had read.
- At 05:40 UTC, the load 48 hours before a target hour is only 7 to 31 hours old, and SMARD still changes such hours: by up to 26 MW between 25 and 26 December 2026, and by up to 390 MW between 26 and 27 December. In the rehearsal of §12, changes like these moved a replayed forecast by up to 2,278 MW in one hour.
- The history has what an exact replay needs, but neither the backtests nor the replay after a promotion rebuild it. The backtests read the early values, the replay today's.

**Size.** On the first full day in production, 39 runs with an ingest step added 518 rows (below). At about 102 bytes a row with its index, that is about 190,000 rows or 19 MB a year. A run can add at most 50 rows: one for each of the 49 hours it reads again, and one for a new hour. The late corrections add one row for each hour of a corrected month: about 8,800 a year, or 1 MB.

The migration was rehearsed on a Neon branch on 26 December 2026, with two real ingests one right after the other. Runbook: [operations.md](operations.md) (*Keep every load value*).

| Rehearsal (`rehearse-0004`) | |
|---|---|
| Upgrade duration | 12.5 s |
| Rows copied (= `load_actual`) | 51,037 hours, 2021-03-01 00:00 to 2026-12-26 12:00 UTC |
| New table with its index | 5,064 kB, about 102 bytes a row |
| First real ingest on the branch, 14:43 UTC (production's last one: 14:20): hours new or changed | 15: 1 new, and all 14 earlier hours since midnight in Berlin changed, by at most 12.25 MW |
| Second real ingest, 16 seconds later | 0 |
| Hours whose newest value in the history is not the one in `load_actual` | 0 after the upgrade, 0 after both ingests |
| Downgrade → upgrade: rows in the history | 51,052 → 51,038 (the 14 older values are gone) → `alembic check` clean |
| Dashboard role can read the new table | yes, without a `GRANT` |
| Database size before the upgrade / at the end | 87 MB / 92 MB |

Counted in production one day after the upgrade:

| First full day in production, from 26 December 2026, 21:29 UTC | |
|---|---|
| Runs with an ingest step | 39; 34 of them stored something |
| Rows added to the history | 518: 21 new hours and 497 changed values |
| Greatest age at which a value changed | 48.4 hours |
| Hours whose newest value in the history is not the one in `load_actual` | 0 |

The nightly re-read was tried on a copy of the local database on 27 December 2026, with SMARD's real answers. That copy ended on 17 September, so it had the early values of July to mid-September. Runbook: [operations.md](operations.md) (*Read the late corrections*).

| On a copy of the local database (SQLite) | |
|---|---|
| Hours read again, in 15 windows | 4,752, 2026-06-10 12:00 to 2026-12-25 11:00 UTC, in 8 s |
| Hours corrected in July / August / to 15 September 2026 | 744 / 744 / 352, by 1,169 / 1,343 / 1,453 MW on average |
| Early values that changed | 0 of 51,061 |
| The same step again | 0 hours changed |
| Live scores over 30, 90 and 180 days and both one-year backtests, before and after the step | identical |
| Reading the early values of 180 days, with 40 values per hour in the history | 0.4 s |

It was then rehearsed on a Neon branch of production the same day, started from a laptop:

| Rehearsal (`rehearse-corrections`) | |
|---|---|
| Whole run with `--gap-scan now` | 39.1 s, of which the new step took about 11 s, 15 of 15 windows |
| Hours corrected in July / August / September 2026 | 744 / 744 / 720, every hour, by 1,169 / 1,343 / 1,405 MW on average |
| Late changes in October / November | 23 / 7 hours, by 85 / 9 MW on average |
| Their days, hours (Berlin time) and largest change | 7 Oct, 00–11: 9 MW; 12 Oct, 00–01: 771 MW; 23 Oct, 13–20: 159 MW; 25 Oct, 00: 2 MW; 2 Nov, 00–01: 35 MW; 7 Nov, 00–04: 3 MW |
| Hours whose newest value in the history is not the one in `load_actual` | 0 before, 0 after the step, 0 after the way back |
| The same step again | 0 hours changed |
| Live scores over 30, 90 and 180 days to 20 December 22:00 UTC, before and after the step | identical (the official forecast alone over 180 days: 1,843 MW) |
| The way back (runbook, *Rollback*) | no corrected month left |
| Reading the early values of 180 days, with 40 more values per hour in the history | 0.7 s |

## 16. Bridge days, the days around a holiday, and Christmas

**The problem.** v3, the live model until 1 January 2027, knows the nationwide holidays, but nothing about the days next to them. It has no input that tells the Friday after Ascension Day from any other Friday. In the three years to 7 November 2026, its recipe forecast too much load on every one of the 7 bridge days, by 4,257 MW on average. Its average error (MAE) was 4,355 MW on these days and 1,886 MW from 22 December to 6 January, against 1,412 MW on ordinary days.

**The four inputs** (`make_holiday_flags` in `src/features/build_features.py`). Each one is 0 or 1 for a whole day in Berlin time. "Holiday" means the nine nationwide ones.

| Input | It is 1 on |
|---|---|
| `is_bridge_day` | a Friday after a holiday or a Monday before one, if the day itself is not a holiday |
| `is_day_before_holiday` | every day before a holiday, weekends and holidays included |
| `is_day_after_holiday` | every day after a holiday, weekends and holidays included |
| `is_christmas_period` | 22 December to 6 January |

- **The turn of the year.** 31 December is the day before a holiday of the *next* year. The training sees five years at once, the morning forecast about ten days, and both must give the same flags. So the code looks up the holidays from one day before the frame to one day after it. A test builds every day from 15 December to 10 January alone and compares it with one long frame.
- **Dropped:** a day counter for December. It was measured too and added nothing.

**Older models keep working.** Until now a model was refused unless the columns were exactly those of its training, in the same order. The new columns alone would have stopped v3 in three places: the morning forecast, the comparison with a challenger, and the check after a promotion, which does the rollback (§12). Now a model is refused only if one of its inputs is missing, or is a load value too recent for its horizon. The second part stops leakage. Every model picks its inputs by name, and the log names the columns it was trained without.
- **The retraining loop can judge new inputs.** The challenger gets all 23, v3 keeps its 19, and both are scored on the same hours. A model that the loop promotes also gets the check after 7 live days; one promoted by `bootstrap` does not.
- **The way back has an order.** Old code cannot build the inputs of a newer model. So first promote the old version, then revert the code ([operations.md](operations.md)).

**How the gain was measured** (29 December 2026, on a copy of the local database, with load up to 28 December 02:00 UTC). For each test period, the live training code trained one model with the four inputs and one without, on everything known before the period. The load is the early value of each hour (§15), the weather is the measured one. Every model was trained with four random seeds, and the tables show the average of the four errors. The intervals resample whole weeks, as in §11.

| Test period | MAE without (MW) | MAE with (MW) | Lower by | 95 % interval |
|---|---:|---:|---:|---:|
| 8 November 2023 to 7 November 2024 | 1,466 | 1,401 | 4.4 % | 1.7 to 7.5 % |
| 8 November 2024 to 7 November 2025 | 1,406 | 1,343 | 4.5 % | 2.2 to 7.0 % |
| 8 November 2025 to 7 November 2026 | 1,537 | 1,487 | 3.2 % | 1.4 to 5.4 % |
| **The three years together** | **1,469** | **1,411** | **4.0 %** | **2.6 to 5.4 %** |

| Kind of day, in the three years | Days | MAE without (MW) | MAE with (MW) | Lower by |
|---|---:|---:|---:|---:|
| Bridge days | 7 | 4,355 | 1,531 | 65 % |
| Other days before or after a holiday | 31 | 2,020 | 1,566 | 22 % |
| 22 December to 6 January (with 2 of the bridge days) | 48 | 1,886 | 1,728 | 8 % |
| The holidays themselves, outside this period | 18 | 1,565 | 1,598 | 2 % higher |
| Ordinary days | 994 | 1,412 | 1,387 | 1.8 % (0.8 to 2.9 %) |

**The year without a gain.** From 8 November 2022 to 7 November 2023 the inputs changed nothing overall: 2,046 MW without, 2,043 MW with (0.1 % lower, 95 % interval −0.9 to +1.2 %). Ordinary days were 1.4 % worse. The training data of that test held only one Christmas; whether that is the reason was not checked.

**The rehearsal** (29 December 2026, on the same copy, with a temporary MLflow store). The old code trained a stand-in for v3 on the data up to 2 November.

| Step | Result |
|---|---|
| The stand-in for v3 | 19 inputs, cross-validation MAE 1,500 MW (v3: 1,496 MW) |
| Its forecasts for 8 mornings (193 hours), old code against new code | identical |
| The retraining loop, forced, on 14 to 28 December | promoted: the challenger with 23 inputs had 4.8 % lower MAE (1,651 against 1,735 MW), and its cross-validation beat every simple rule |
| The old code with the new model | refused: `train/serve feature mismatch` |
| The stand-in promoted back, then the new code and the old code | the same 193 hours again, identical |
| The check after 7 live days, for a model with 23 inputs as if promoted on 18 December | `CONFIRMED`: 168 of 168 hours replayed for both models, +0.7 % |
| The same check with a margin of −100 %, to force a rollback | `ROLLED_BACK`: the stand-in serves again |

**Runs A and B: the fair number for the inputs** (29 December 2026, before the merge). Two evaluate-only `bootstrap` runs in the cloud, on production's data: A from `main` with 19 inputs ([#8](https://github.com/laabidi-ahmed-ai/germany-electricity-load-forecasting-mlops/actions/runs/52572859704)), B from the branch with 23 ([#9](https://github.com/laabidi-ahmed-ai/germany-electricity-load-forecasting-mlops/actions/runs/52578266583)). Both trained the backtest model on the same 42,171 hours and had the same simple rules and the same official forecast (2,096 MW). Target days 30 December 2025 to 29 December 2026, 8,740 hours, early load values. The rule was fixed before the runs: no merge unless B is better than A in the cross-validation and in the backtest's headline row.

| | A: 19 inputs | B: 23 inputs |
|---|---:|---:|
| Cross-validation, MAE / MAPE | 1,526 MW / 2.88 % | 1,470 MW / 2.77 % (3.7 % lower) |
| Backtest with the weather forecast of each morning, MAE / MAPE | 1,581 MW / 2.97 % | 1,521 MW / 2.85 % (3.8 % lower) |
| Lower than the official forecast by (95 % interval) | 24.6 % (17.8 to 30.9 %) | 27.4 % (20.7 to 33.7 %) |
| Days won, of 365 | 247 | 251 |
| Backtest with measured weather, MAE | 1,542 MW | 1,475 MW |
| MLflow run | `c745a13af0154a00bb5e8059d657965b` | `38aa9900b5df4980a8e8b0ecc0dad256` |

B was better in 9 of the 12 months of the cross-validation. Its full backtest table is in [results.md](results.md#3-one-year-backtest).

**Run C: the retraining loop, without changing anything** (29 December 2026, [`monitor-retrain` #267](https://github.com/laabidi-ahmed-ai/germany-electricity-load-forecasting-mlops/actions/runs/52587906012), forced, as a dry run, from the branch). The new code accepted v3, and the log named the four inputs v3 does not have. The challenger had 7.6 % lower MAE than v3 on 15 to 29 December (1,601 against 1,733 MW, 336 hours) and passed the cross-validation gate (1,470 MW). The change was merged the same day. No forced run followed: the regular daily pass had to decide.

**The promotion of v4** (1 January 2027, [`monitor-retrain` #278](https://github.com/laabidi-ahmed-ai/germany-electricity-load-forecasting-mlops/actions/runs/53095999532), 05:43 to 05:48 UTC). It was the regular daily pass, on the day the cooldown ended. Nobody started it.

| | |
|---|---|
| Why it trained | The drift trigger: 5 of the 7 monitored inputs had moved. v3's live error was under its limits |
| Gate 1: the last 14 days, 17 to 31 December 2026, 336 hours | Challenger 1,491 MW / 2.96 %, v3 1,624 MW / 3.20 %: 8.2 % lower, at least 3 % needed |
| Gate 2: cross-validation, 5 January to 31 December 2026 | 1,479 MW / 2.79 %, 50.6 % lower than "same hour last week" (2,993 MW), 12 of 12 folds won |
| v4 | Trained on 50,979 hours up to 31 December 2026 02:00 UTC, 1,227 trees, live since 05:48 UTC |
| MLflow runs | Training `923d8f6bd6a445ef9df6742f26e894b6`, decision `7e100eebca4d43da8f8ad6a878f52217` |
| The way back | `python -m src.models.registry --promote 3` |

**The 8.2 % is not the gain of the inputs alone.**
- The challenger had also learned from about six more weeks than v3.
- The 14 days contain Christmas, one of the periods the inputs were made for.
- On 25 December, a challenger without the inputs was only 2.1 % better than v3 and was rejected. That was on another 14 days, so the two numbers cannot be subtracted.
- The fair number is A against B: the same data and the same days, only the inputs differ.

**What is not proven yet.**
- **v4 has not made a live forecast yet.** State of 2 January 2027, 10:50 UTC: SMARD has published no load after 31 December 02:00 UTC. A forecast for 3 January needs the load up to 1 January 22:00 UTC. All seven `forecast` runs of 1 and 2 January failed (#200 to #206). v4 is not the cause: the first of them started before the promotion.
- **The check after 7 live days is open,** with 0 of 7 days. It replays v3 and v4 on the same inputs. If v4's MAE is more than 5 % higher, v3 comes back (§12).
- **On ordinary days the gain is small.** From 3 November to 21 December 2026, seven weeks without a holiday, there was none: the MAE was 1,589 MW with and without the inputs.
- **The test years are not an independent test.** The inputs were chosen after looking at the three years to 7 November 2026, and most of the year of runs A and B lies in them. Only the days from 22 December 2026 on came later. Up to 28 December 02:00 UTC, the inputs lowered the MAE from 2,108 to 1,820 MW (official forecast: 1,828 MW). That is less than one week.
- **Forecast weather was tested on one year only.** Runs A and B used the weather forecast of each morning. The tables over three years used measured weather, which a live forecast does not have.

## 17. A forecast also when SMARD's load is late

**The problem.** Each hour of tomorrow is forecast from the load 48 hours and 168 hours before it. When SMARD stopped publishing, the load 48 hours before was missing, the job refused to run, and the day was lost: 25 and 26 November and 4 December 2026 (§2).

**What was considered.**
- **Leave the 48-hour input empty.** LightGBM accepts that, but the model was never trained on it. In the test below its error was 3,560 MW, 70 % higher than the official forecast's.
- **A second model without this input.** It works, but it is less accurate (table below), and it would have to be trained, checked and promoted next to the first one.
- **Let the live model estimate the missing hours.** This is what was built.

**How it works** (`missing_load_hours` and `estimate_load` in `src/serving/forecast.py`).
- **When.** Only if load is missing that the forecast needs: the newest load is too old, or there is a hole. Holes of up to 3 hours are still interpolated first. If nothing is missing, the forecast is exactly the same as before.
- **In steps of 48 hours.** First the model estimates the missing hours whose own inputs are known. Then it estimates the next ones from those estimates, and at last it forecasts tomorrow. Each estimate uses the training feature code and the weather stored for that hour, and no load younger than 48 hours before it.
- **Only what is needed.** For tomorrow, the day 48 hours earlier is needed, then the same hours another 48 hours back, and so on. With load two days late, 43 hours are missing, but only 24 are estimated.
- **The limit.** The load one week before every hour of tomorrow must be real. So the last hour of tomorrow is at most 168 hours after the newest load. On a normal morning it is about 43 hours after it, so the load can be about five days late. Beyond that the job refuses, as before.
- **Never stored as load.** The estimates live only inside that forecast. `load_actual` and its history keep only SMARD's values.
- **Its own name.** The forecast is stored with the horizon `d_plus_1_estimated` instead of `d_plus_1`, with the same deadline. No migration was needed. It is not a horizon a model can be trained or registered for.
- **The retries.** The 05:40 run stores such a forecast at once. The runs at 07:40 and 09:40 UTC replace it with a normal one if the load has come and the deadline has not passed. Otherwise they do nothing.
- **It counts.** It is scored and counted as on time like any other forecast, because it is what the system said on time. The dashboard says under the chart that the load was estimated.

**How it was tested** (2 January 2027, on a local copy of the data, seed 42). For each of 360 mornings, the test pretended that SMARD had stopped 1 to 5 days earlier. The rules were strict:
- The load was cut at the pretended newest hour before anything else. As a check, all later load was replaced by random numbers on 15 mornings (2,160 hours). Not one forecast changed.
- The missing hours and the target day got only weather forecasts that were public by 05:40 UTC that morning (§11).
- The training data ended before the newest hour. One model, trained on data up to 29 December 2025 with v4's training code and inputs, made all forecasts.
- The forecasts come from the function the daily job uses, `make_day_ahead_forecast`.

Average error (MAE) in MW. In brackets: how much lower it is than the official forecast's.

| | 360 days, 4 January to 29 December 2026 | 140 of these days, with only first published load values |
|---|---:|---:|
| Official forecast | 2,100 | 1,923 |
| Load on time | 1,533 (27.0 %) | 1,493 (22.4 %) |
| **Load 1 day late, missing hours estimated** | **1,642 (21.8 %)** | **1,601 (16.8 %)** |
| 2 days late | 1,679 (20.0 %) | 1,646 (14.4 %) |
| 3 days late | 1,703 (18.9 %) | 1,675 (12.9 %) |
| 4 days late | 1,712 (18.4 %) | 1,684 (12.5 %) |
| 5 days late | 1,713 (18.4 %) | 1,685 (12.4 %) |
| A separate model without the 48-hour load | 1,772 (15.6 %) | 1,726 (10.3 %) |
| Same hour last week | 2,974 (41.6 % higher) | 2,721 (41.5 % higher) |

**The right column is the closest to live.** Up to June 2026 only SMARD's corrected load exists, and it flatters the model (§11, limit 4). The 140 days are 14 July to 14 September and 14 October to 29 December 2026, where every load value is from before SMARD's late monthly correction (§15).

**Two earlier years,** with the same rules, every second day, and only corrected load:

| | Days | Load on time | 1 to 5 days late | Official forecast |
|---|---:|---:|---:|---:|
| 2024 | 173 | 1,464 MW | 1,518 to 1,582 MW | 1,844 MW |
| 2025 | 179 | 1,408 MW | 1,485 to 1,551 MW | 1,930 MW |

**The days that were really lost,** with a model trained up to 2 November 2026 and the weather forecasts of those mornings:

| Target day | Newest load | With estimated load | Official forecast |
|---|---|---:|---:|
| 25 November 2026 | 23 November 09:00 UTC | 4,043 MW | 5,731 MW |
| 26 November 2026 | 23 November 09:00 UTC | 3,268 MW | 4,001 MW |
| 4 December 2026 | 2 December 15:00 UTC | 1,087 MW | 2,516 MW |

**The limits of these numbers.**
- **The gain after a long outage is uncertain.** With load 5 days late, the 95 % interval (blocks of 7 days) is 10.5 to 25.7 % on the 360 days, and 1.4 to 21.5 % on the 140 days.
- **It is a replay, not a live record.** The system has not yet been scored on a live forecast with estimated load.
- **One model per year.** Another model could give other numbers.
- **The weather is a little too old.** For the missing hours, the live job has fresher weather than this test. That works against the model.
- **An outage at a bad time is not tested separately,** for example over Christmas or during a cold spell.

**No change for a normal morning.** Old and new code made the same forecasts on 363 mornings of 2026 (8,712 hours), bit for bit, with all their inputs.

**The rehearsal** (2 January 2027, 14:47 UTC, on a copy of the local database with a newly trained model and a temporary MLflow store). SMARD really was down: its newest load was from 31 December 02:00 UTC. Only the clock was changed for the steps with a time, and the missing load was made up by hand.

| Step | Result |
|---|---|
| The job, with the real clock | A forecast for 3 January with 24 estimated hours, stored as `d_plus_1_estimated`; late, because it was after noon |
| The old code on the same data | `NoDataError`, no forecast |
| 05:40 | The same forecast, 5.3 h before the deadline |
| 07:40, load still missing | Nothing stored |
| 08:40, only part of the load there | Nothing stored |
| 09:40, all the load there | A normal forecast, `d_plus_1` |
| 10:30 | Nothing stored |
| Another copy: load complete at 11:05, after the deadline | Nothing stored, the first forecast stays |
| The old dashboard and the old monitoring with such a forecast stored | Both stop with an error. After the SQL of the [runbook](operations.md#daily-timeline-utc), both work again |

**What is not covered.**
- **The check after a promotion reads later load on such days.** It rebuilds the forecasts of both models from the real load, which SMARD published only after the issue. It is the same load for both models and is used only to compare them (§12). If the load never comes, those hours are left out.
- **The estimates are not kept.** An estimated forecast can be told apart by its name, but the estimated load hours and their weather are not stored, so it cannot be rebuilt exactly.
- **An outage of about a week or more** still loses the day.
