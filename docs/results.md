# Results

How good the forecast is, how it was measured, and what the numbers do not show. "Official" means the day-ahead load forecast that the German grid operators publish on SMARD.

1. [How the two forecasts are compared](#1-how-the-two-forecasts-are-compared)
2. [Live record](#2-live-record)
3. [One-year backtest](#3-one-year-backtest)
4. [Cross-validation against simple rules](#4-cross-validation-against-simple-rules)
5. [Model versions](#5-model-versions)
6. [The first model (v1), for the record](#6-the-first-model-v1-for-the-record)

## 1. How the two forecasts are compared

- **Same task:** every hour of tomorrow, 00:00–24:00 Berlin time, forecast the day before.
- **Same hours, same source:** both are scored on exactly the same hours, against the actual load of the same SMARD region (Germany).
- **Early load values:** SMARD corrects whole months of load about ten weeks after they end. An hour is scored on the last value read within 7 days after it or, if there is none, on the earliest one, so a correction does not change a past score ([engineering log §15](engineering-log.md#15-every-load-value-kept)). For the backtest year, see limit 4 in section 3.
- **On time only:** my forecast counts only if it was issued by 12:00 Berlin on the day before, when the day-ahead auction closes. A late forecast is stored, and shown while it is the newest one, but never scored.
- **Two measures:** MAE is the average error in MW, MAPE the average error in %. "Lower" compares MAEs unless it says otherwise.

## 2. Live record

As of 21 December 2026. All three rows are forecasts of v3. v4 took over on 1 January 2027, so none of this is its record yet. The [dashboard](https://germany-electricity-load-forecasting.streamlit.app) updates it every day.

| Period | Hours | Model | Official | The model's error is |
|---|---:|---:|---:|---:|
| **Last 30 days** | 645 | **1,736 MW** (2.90 %) | 2,443 MW (3.97 %) | **28.9 % lower** |
| Last 7 days | 165 | 1,516 MW (2.59 %) | 1,460 MW (2.55 %) | 3.8 % higher |
| v3 from 4 Nov to 21 Dec | 1,077 | 2.73 % | 3.73 % | 26.8 % lower (MAPE) |

- **It does not win every day.** Since 4 November the model had the lower error on 27 of the 45 days with at least 20 scored hours. On those days it was ahead by 2.4 percentage points on average; on the other 18 it was behind by 1.1.
- **Not every forecast was on time.** In the last 30 days, 90 % of the hours had a forecast issued by the deadline. None was issued on time for 25 and 26 November (a SMARD outage) and for 4 December (SMARD's load came late that morning): [engineering log §2](engineering-log.md#2-incident-log).
- **No later information.** Each forecast used the load SMARD had published by then, and these hours are scored on the values SMARD published first (limit 4 below).
- **Where the rows come from.** The first two are on the dashboard. The third averages the dashboard's daily values, weighted by scored hours; those are in %, so there is no MW figure.

## 3. One-year backtest

One model, trained once with v4's training code and its 23 inputs on data up to 29 December 2025, then used to replay every morning of the following year without retraining. Target days 30 December 2025 to 29 December 2026, 8,740 hours. Each morning is replayed at 05:40 UTC, with the weather forecast that existed at that moment. Method: [engineering log §11](engineering-log.md#11-the-fair-backtest-each-issue-replayed-with-the-weather-it-had).

| Weather the model was given | MAE (MW) | MAPE (%) | MAE lower than official | 95 % interval | Days won |
|---|---:|---:|---:|---:|---:|
| **The forecast available that morning (headline)** | **1,521** | **2.85** | **27.4 %** | **20.7 to 33.7 %** | **251** |
| The two-day-old forecast for every hour (check) | 1,522 | 2.85 | 27.4 % | 20.6 to 33.7 % | 249 |
| Measured weather (not possible live) | 1,475 | 2.77 | 29.6 % | 22.4 to 36.3 % | 262 |
| Official forecast | 2,096 | 3.92 | | | |

*Days won:* target days, of 365, on which the model's daily MAE was lower than the official forecast's. *Source:* [`bootstrap` run #9](https://github.com/laabidi-ahmed-ai/germany-electricity-load-forecasting-mlops/actions/runs/52578266583), 29 December 2026.

The headline before this one was 22.0 %, from run #7 of November 2026: the year to 6 November 2026, without the new inputs. Its table is in [engineering log §11](engineering-log.md#11-the-fair-backtest-each-issue-replayed-with-the-weather-it-had).

- **The gain is not luck.** The whole 95 % interval is above zero. It comes from a block bootstrap over whole weeks, because errors on neighbouring days are linked.
- **It wins every month.** The model's MAE was lower than the official forecast's in every calendar month of the year.
- **Better weather would add little.** Even with the weather that really came, the gain would only be 2.2 points higher.
- **The new inputs bring 2.8 of the 27.4 points.** On the same days and the same data, v3's 19 inputs gave 24.6 % ([engineering log §16](engineering-log.md#16-bridge-days-the-days-around-a-holiday-and-christmas)).
- **Three days that stand out, from a local copy.** These numbers are not from the run above. On 2 January 2027 I repeated the backtest on my computer, with the same code and target days. That copy of the data differs from production in September. There too the model's MAE was 27.4 % lower than the official forecast's (1,532 against 2,109 MW).
  - *Worst day:* 2 November 2026, with 10.0 % error against 4.9 % for the official forecast.
  - *Largest loss against the official forecast:* Corpus Christi, 4 June 2026, with 9.3 % against 1.3 % (4,579 against 620 MW). It is a holiday in some states only, and the model knows no regional holidays.
  - *A bridge day:* on the Friday after Ascension Day, 15 May 2026, the error was 4,083 MW without the new inputs and 1,135 MW with them. The official forecast had 4,445 MW.

**Limits**

1. **One year, one model.** Another year could give another number.
2. **The official forecast is scored as stored today,** not exactly as it stood at its deadline. Its revisions are kept only since 4 November 2026.
3. **The replayed weather is older than live.** The archive only offers forecasts about a day older than the ones the live job reads.
4. **The load is corrected load, and that flatters the model.** SMARD publishes a first value for each hour, then replaces the whole month with corrected values about ten weeks after it ends. For 50.2 % of the backtest hours (up to 30 June 2026) only the corrected load exists, also where the model uses it as an input. A live forecast only has the first values. From July 2026 on, the backtest uses the early values, like the live scores ([engineering log §15](engineering-log.md#15-every-load-value-kept)).
   - I measured the effect where I have both versions, 1 July to 16 September 2026 (measured weather, without the new inputs, checked once on 21 December 2026):

     | Load used | Model | Official | Model's error is |
     |---|---:|---:|---:|
     | First values everywhere, as in live scoring | 1,425 MW | 1,648 MW | 13.5 % lower |
     | First values as inputs, scored on corrected load | 1,609 MW | 1,903 MW | 15.5 % lower |
     | Corrected values everywhere | 1,404 MW | 1,903 MW | 26.2 % lower |

   - So the model wins each time, but by less without the corrected inputs: the early values are the stricter choice. That is measured only for these weeks, 1 July to mid-September 2026. The effect on the whole year is unknown, because the first values of the earlier months were not kept.
5. **I chose the new inputs after seeing most of this year.** I had looked at the three years to 7 November 2026. So this backtest is not an independent test of what they bring.

Limit 3 works against the model, limits 4 and 5 for it. That is why 27.4 % is neither a lower nor an upper bound for the live result, and why the live record comes first on this page.

## 4. Cross-validation against simple rules

v4's own training run, on 1 January 2027: 12 one-month folds, 5 January to 31 December 2026, each trained only on the data before it. 23 features.

| Model | MAE (MW) | MAPE (%) |
|---|---:|---:|
| Same hour, 2 days ago | 6,210 | 11.88 |
| Same hour, last week | 2,993 | 5.65 |
| **LightGBM** | **1,479** | **2.79** |

LightGBM's MAE is 50.6 % lower than the best simple rule, and it wins all 12 folds. The MAPE of the two simple rules is the average of the rounded values of the 12 folds. *Source:* [`monitor-retrain` run #278](https://github.com/laabidi-ahmed-ai/germany-electricity-load-forecasting-mlops/actions/runs/53095999532), MLflow run `923d8f6bd6a445ef9df6742f26e894b6`.

## 5. Model versions

| Version | Task | Trained on data to | CV MAPE | What changed |
|---|---|---|---:|---|
| v1 | the 24 hours after the latest known load | 17 Sep 2026 | 2.44 % | first live model |
| v2 | tomorrow, 00:00–24:00 Berlin | 1 Nov 2026 | 2.87 % | the official forecast's task ([log §5](engineering-log.md#5-from-the-next-24-hours-to-the-official-task-the-calendar-day-d1-champion)) |
| v3 (live from 2 Nov 2026 to 1 Jan 2027) | tomorrow, 00:00–24:00 Berlin | 2 Nov 2026 | 2.84 % | refit on all data after early stopping ([log §7](engineering-log.md#7-refitting-after-early-stopping-measured)) |
| **v4** (live since 1 Jan 2027) | tomorrow, 00:00–24:00 Berlin | 31 Dec 2026 | 2.79 % | four inputs for bridge days, the days around a holiday and Christmas; the first model that the retraining loop promoted ([log §16](engineering-log.md#16-bridge-days-the-days-around-a-holiday-and-christmas)) |

Each CV MAPE is from the registered model's own training run, the value the dashboard shows. The 2.43 % for v1 in section 6 is from an earlier run on my computer.

The values of v3 and v4 cover different months, so they do not show the gain. On the same months it is 2.88 % with v3's inputs and 2.77 % with v4's ([log §16](engineering-log.md#16-bridge-days-the-days-around-a-holiday-and-christmas), runs A and B).

v1's error looks lower, but its task was easier: fewer hours ahead, and more recent load as input. It is like comparing a 100 m time with a 200 m time.

## 6. The first model (v1), for the record

v1 forecast the 24 hours after the latest published load, 1–24 hours ahead with same-morning weather. The official forecast is made the day before for the whole calendar day, so this comparison favoured v1.

| Offline, 2021–2026 | MAE (MW) | MAPE (%) |
|---|---:|---:|
| Same hour, 24 h ago | 3,929 | 7.43 |
| Same hour, last week | 2,937 | 5.53 |
| **LightGBM (v1)** | **1,286** | **2.43** |
| Official forecast | – | 3.85 |

The LightGBM row and the two simple rules are the 12-fold cross-validation of a training run on my computer early on 17 September 2026 (local MLflow run `43491aa3bd974731a6705d4494058f9c`). The v1 that went live was trained again in the cloud that evening ([`bootstrap` run #1](https://github.com/laabidi-ahmed-ai/germany-electricity-load-forecasting-mlops/actions/runs/35249559277)), and its own cross-validation gave 2.44 % (section 5).

It beat the official forecast in 12 of 12 monthly windows of a backtest with measured weather.

| Live, to 15 October 2026 | Hours | Model MAPE | Official MAPE | Model's MAE is |
|---|---:|---:|---:|---:|
| Last 7 days | 163 | 3.16 % | 3.17 % | 2.5 % lower |
| Last 30 days | 636 | 2.81 % | 3.24 % | 13.5 % lower |

The first half of October was hard for both forecasts ([log §3](engineering-log.md#3-the-retraining-loop-exercised-on-live-data)).

**To re-run the backtest:** [operations.md](operations.md#run-the-fair-backtest-d1).
