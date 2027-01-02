"""Day-ahead forecast generation shared by the API and the batch job.

Serving-time features come from the same code path as training, ``build_feature_frame``.
Before every prediction, ``LoadedModel.check_features`` refuses a frame that lacks one of the
champion's inputs, or has it only as a load column too recent for the champion's horizon. The
champion then picks its inputs by name, so columns it was trained without do no harm. The only
difference to training is the content of the weather columns (Open-Meteo forecast values where
no reanalysis exists yet).

The target window depends on the champion's horizon (``target_window``):

* ``day_ahead``: ``(L, L + 24h]`` for the latest stored actual load L - with the 24-hour
  information cutoff those are exactly the hours whose lags are fully observed;
* ``d_plus_1``: every hour of the next local (Berlin) calendar day - 23, 24 or 25 hours -
  the same target as the official forecast.

Per request / batch run: read the last ``HISTORY_HOURS`` of load, bridge gaps of at
most ``MAX_FILLED_GAP_HOURS`` missing hours by linear interpolation (a late SMARD
publication otherwise breaks a lag feature and stops the whole forecast), make sure
per-city weather covers the target hours - every expected city by name, every variable
filled - (fetching and validating the Open-Meteo forecast if not; archive rows always
win), append the target hours with NaN load, build the frame with
``dropna=False``, select the day-ahead features and predict.

Late load. If the newest load is too old for the 48-hour cutoff, or has a longer gap, a
``d_plus_1`` model first estimates the missing hours that the forecast needs, and its
estimates then serve as load lags (``missing_load_hours``, ``estimate_load``). Only this case
feeds predictions back in. Each estimate is made like a forecast: the training feature code,
load at least 48 hours older than the hour, and the weather stored for it. It works as long as
the load one week before every target hour is real, so at most until the last target hour is
``MAX_LEAD_HOURS`` after the newest load. Beyond that, and for a rolling horizon, missing load
raises ``NoDataError``. Such a forecast is stored under its own horizon name,
``D_PLUS_1_ESTIMATED``, with the deadline of ``d_plus_1``.

Interpolated and estimated hours live only in the served frame: they are never written back to
``load_actual`` or its history.

``store_forecast`` keeps every issue: its rows, keyed by ``issued_at`` too, and the
per-city weather of the target hours exactly as the forecast read it, in one transaction.
An issue after its horizon's deadline (``Horizon.issue_deadline``) is stored but not scored.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from sqlalchemy.engine import Engine

from src.data import db
from src.data.db import SOURCE_SMARD
from src.data.validation import DataValidationError, drop_bad_rows, validate_weather
from src.data.weather_client import (
    GERMAN_CITIES,
    SOURCE_ARCHIVE,
    WEATHER_VARS,
    WeatherClient,
    national_average,
)
from src.features.build_features import (
    LAG_HOURS,
    LOCAL_TZ,
    TARGET,
    WEATHER_COLUMNS,
    build_feature_frame,
)
from src.features.horizons import (
    D_PLUS_1_ESTIMATED,
    DAY_AHEAD,
    ISSUE_HORIZONS,
    Horizon,
    most_recent_load_lag,
    select_features,
)
from src.models.registry import LoadedModel

log = logging.getLogger(__name__)

DAY_AHEAD_HOURS = 24
# Three weeks. A normal forecast reads back to 149 h before the latest actual. An hour to estimate
# needs the load a week before it, and if that hour is missing too, the load another week back.
HISTORY_HOURS = 24 * 21
MAX_FILLED_GAP_HOURS = 3  # a longer run of missing hours is estimated, or stops the forecast
# A target hour is never forecast without the real load one week before it.
MAX_LEAD_HOURS = 168


class NoDataError(RuntimeError):
    """Raised when the database lacks actual load that the forecast cannot do without."""


class HoursError(ValueError):
    """Raised when the model cannot forecast the requested number of hours."""


@dataclass
class ForecastResult:
    issued_at: pd.Timestamp
    last_actual: pd.Timestamp
    target_start: pd.Timestamp
    target_end: pd.Timestamp
    model_name: str
    model_version: str
    horizon: str  # as stored: the model's, or D_PLUS_1_ESTIMATED
    estimated_hours: int  # missing load hours the model estimated first; 0 = a normal forecast
    features: list[str]
    frame: pd.DataFrame  # index timestamp_utc; columns: forecast_mw + the served features
    weather: pd.DataFrame  # the per-city weather_hourly rows of the target hours, as read

    @property
    def forecast(self) -> pd.DataFrame:
        return self.frame[["forecast_mw"]].reset_index()

    @property
    def deadline_margin_hours(self) -> float:
        """Hours from the issue to its earliest deadline; negative = too late to be scored."""
        deadline = ISSUE_HORIZONS[self.horizon].issue_deadline(self.frame.index).min()
        return (deadline - self.issued_at) / pd.Timedelta(hours=1)


# --- Feature reconstruction ---
def fill_short_gaps(
    history: pd.DataFrame, end: pd.Timestamp, max_gap: int = MAX_FILLED_GAP_HOURS
) -> pd.DataFrame:
    """Interpolate runs of at most ``max_gap`` missing hours inside ``history`` (up to ``end``).

    Longer runs stay missing: the model estimates them, or the lag check downstream rejects
    them. Hours before the first observation are never invented.
    """
    load = history.set_index("timestamp_utc")[TARGET]
    hours = pd.date_range(load.index.min(), end, freq="h", tz="UTC", name="timestamp_utc")
    load = load.reindex(hours)
    missing = load.isna()
    if not missing.any():
        return history
    run_len = missing.groupby((missing != missing.shift()).cumsum()).transform("sum")
    short = missing & (run_len <= max_gap)
    filled = load.where(~short, load.interpolate(method="time", limit_area="inside"))
    n_filled = int((short & filled.notna()).sum())
    if n_filled:
        log.warning(
            "interpolated %d missing load hour(s) for serving (gaps <= %dh): %s",
            n_filled,
            max_gap,
            [f"{t:%Y-%m-%d %H:%M}" for t in filled.index[short & filled.notna()]],
        )
    return filled.rename(TARGET).reset_index().dropna(subset=[TARGET])


def forecast_window(last_actual: pd.Timestamp, hours: int = DAY_AHEAD_HOURS) -> pd.DatetimeIndex:
    """Target hours ``(last_actual, last_actual + hours]``; capped at the horizon cutoff."""
    if hours < 1 or hours > DAY_AHEAD.min_lag_hours:
        raise HoursError(
            f"hours must be in [1, {DAY_AHEAD.min_lag_hours}] for an honest day-ahead forecast"
        )
    start = last_actual + pd.Timedelta(hours=1)
    return pd.date_range(start, periods=hours, freq="h", tz="UTC", name="timestamp_utc")


def calendar_day_window(day: pd.Timestamp) -> pd.DatetimeIndex:
    """The UTC hours of the local (Berlin) calendar ``day``: 23, 24 or 25 of them (DST)."""
    day = pd.Timestamp(day).tz_localize(None).normalize()  # local wall-clock date
    start = day.tz_localize(LOCAL_TZ)
    end = (day + pd.Timedelta(days=1)).tz_localize(LOCAL_TZ)
    return pd.date_range(
        start.tz_convert("UTC"),
        end.tz_convert("UTC"),
        freq="h",
        inclusive="left",
        name="timestamp_utc",
    )


def target_window(
    horizon: Horizon,
    last_actual: pd.Timestamp,
    issued: pd.Timestamp,
    hours: int = DAY_AHEAD_HOURS,
) -> pd.DatetimeIndex:
    """The hours to forecast for ``horizon``.

    A rolling horizon takes the next ``hours``. A calendar-day horizon targets the whole local
    day after the issue date: it refuses any ``hours`` but the default, which it does not use,
    and a latest actual more than ``MAX_LEAD_HOURS`` before the last target hour.
    """
    if not horizon.calendar_day:
        return forecast_window(last_actual, hours)
    if hours != DAY_AHEAD_HOURS:
        raise HoursError(
            f"hours={hours} is not possible: a {horizon.name} model always forecasts the whole "
            f"next day (leave hours out, or at {DAY_AHEAD_HOURS})"
        )
    issue_date = db.to_utc(issued).tz_convert(LOCAL_TZ).date()  # dates, not +24h: DST-safe
    target = calendar_day_window(pd.Timestamp(issue_date) + pd.Timedelta(days=1))
    lead = (target.max() - last_actual) / pd.Timedelta(hours=1)
    if lead > MAX_LEAD_HOURS:
        raise NoDataError(
            f"latest actual {last_actual} is {lead:.0f}h before the last target hour "
            f"{target.max()} - beyond the {MAX_LEAD_HOURS}h limit of {horizon.name}"
        )
    return target


def missing_load_hours(
    known: pd.DatetimeIndex, target: pd.DatetimeIndex, horizon: Horizon
) -> pd.DatetimeIndex:
    """The hours without load that the lags of ``target`` need, and that their own estimates need.

    ``known`` is the hours with load. Empty for a normal forecast. Raises ``NoDataError`` if the
    model could not fill them: the load ``MAX_LEAD_HOURS`` before a target hour is missing, or an
    estimate would need load from before the first known hour.
    """
    week_before = target - pd.Timedelta(hours=MAX_LEAD_HOURS)
    lost = week_before[~week_before.isin(known)]
    if len(lost):
        raise NoDataError(
            f"no load for {len(lost)} hour(s) from {lost.min()}, one week before the target hours"
        )
    lags = [pd.Timedelta(hours=k) for k in LAG_HOURS if k >= horizon.min_lag_hours]
    none = target[:0]
    missing, hours = none, target
    while len(hours):  # each pass is at least 48 hours further back than the one before
        needed = none.append([hours - lag for lag in lags])
        hours = needed[~needed.isin(known)].difference(missing)
        if len(hours) and hours.min() < known.min():
            raise NoDataError(f"no load at {hours.min()}, which is needed to estimate later hours")
        missing = missing.union(hours)
    return missing


def estimate_load(
    history: pd.DataFrame, missing: pd.DatetimeIndex, weather_avg: pd.DataFrame, model: LoadedModel
) -> pd.DataFrame:
    """``history`` plus the model's estimates of the ``missing`` hours (``missing_load_hours``).

    First the hours whose load lags are all known, then those that need the first estimates, and
    so on: every step reaches at most 48 hours further.
    """
    while len(missing):
        unknown = pd.DataFrame({"timestamp_utc": missing, TARGET: np.nan})
        frame = build_feature_frame(
            pd.concat([history, unknown], ignore_index=True), weather_avg, dropna=False
        )
        # A selection of built rows keeps the dtypes of training; reindexing would not.
        rows = frame.loc[missing]
        ready = rows[rows[lag_columns(frame, model.horizon)].notna().all(axis=1)]
        estimates = pd.DataFrame({"timestamp_utc": ready.index, TARGET: predict(model, ready)})
        history = pd.concat([history, estimates], ignore_index=True)
        missing = missing.difference(ready.index)
    return history


def lag_columns(frame: pd.DataFrame, horizon: Horizon) -> list[str]:
    """The load lags ``horizon`` allows."""
    allowed = select_features(frame.columns, horizon)
    return [c for c in allowed if most_recent_load_lag(c) is not None]


def predict(model: LoadedModel, rows: pd.DataFrame) -> np.ndarray:
    model.check_features(list(rows.columns))  # every input is there, none is too recent
    pred = model.predict(rows[model.features])
    if not np.isfinite(pred).all():
        raise RuntimeError("model produced non-finite predictions")
    return pred


def missing_weather(engine: Engine, target: pd.DatetimeIndex, cities: list[str]) -> int:
    """Target (hour, city) pairs a forecast fetch could still improve: no row for that city,
    or a *forecast* row with any weather variable NULL. Cities are matched by name, not
    counted. An archive row with a NULL counts as present - a forecast upsert can never
    replace it (archive rows win, ``db.weather_update_where``), so re-fetching for it would
    repeat on every request; it is logged instead."""
    have = db.read_table(engine, db.WeatherHourly, start=target.min(), end=target.max())
    grid = pd.MultiIndex.from_product([target, cities], names=["timestamp_utc", "city"])
    if have.empty:
        return len(grid)
    has_null = have[list(WEATHER_VARS)].isna().any(axis=1)
    archive_nulls = has_null & (have["source"] == SOURCE_ARCHIVE)
    if archive_nulls.any():
        log.warning(
            "%d archive weather row(s) of the target hours have NULL values; kept as they are "
            "(the model handles NaN)",
            int(archive_nulls.sum()),
        )
    usable = have[~has_null | archive_nulls].set_index(["timestamp_utc", "city"]).index
    return int((~grid.isin(usable)).sum())


def ensure_weather(
    engine: Engine, target: pd.DatetimeIndex, weather_client: WeatherClient | None
) -> None:
    """Fetch, validate and upsert the Open-Meteo forecast unless every target hour already has
    usable weather for every expected city.

    The fetch is validated like the ingest's (single bad rows left out, then city set, missing
    values, ranges) and must reach the last target hour. Weather never stops a forecast: a
    failed fetch or a refused answer is logged, nothing is written, and the forecast goes on
    with the stored weather (NaN where missing; the model handles NaN) - as before validation
    existed.
    """
    cities = [c.name for c in (weather_client.cities if weather_client else GERMAN_CITIES)]
    if not missing_weather(engine, target, cities):
        return
    if weather_client is None:
        log.warning(
            "weather incomplete for %s -> %s and no weather client; using NaN",
            target.min(),
            target.max(),
        )
        return
    days_ahead = (
        int(np.ceil((target.max() - pd.Timestamp.now(tz="UTC")) / pd.Timedelta(days=1))) + 1
    )
    try:
        fresh = weather_client.fetch_forecast(past_days=2, forecast_days=max(1, min(days_ahead, 7)))
        fresh, dropped = drop_bad_rows(fresh, step="weather_forecast")
        validate_weather(fresh, expected_cities=cities, forecast_until=target.max())
    except DataValidationError as err:
        log.warning("weather forecast refused, nothing written; using stored weather: %s", err)
        return
    except Exception as err:  # a provider outage must not stop the forecast
        log.warning("weather forecast fetch failed; using stored weather: %s", err)
        return
    n = db.upsert_dataframe(engine, db.WeatherHourly, fresh, update_where=db.weather_update_where)
    log.info("weather forecast refreshed: %d rows upserted, %d bad row(s) left out", n, dropped)
    left = missing_weather(engine, target, cities)
    if left:
        log.warning("%d target (hour, city) pairs still lack usable weather; using NaN", left)


def build_serving_features(
    engine: Engine,
    *,
    weather_client: WeatherClient | None = None,
    horizon: Horizon = DAY_AHEAD,
    hours: int = DAY_AHEAD_HOURS,
    as_of: pd.Timestamp | None = None,
    model: LoadedModel | None = None,
) -> tuple[pd.DataFrame, pd.Timestamp, pd.DataFrame, int]:
    """Return ``(full feature frame for the target hours, last_actual, weather, estimated hours)``.

    ``weather`` is the per-city ``weather_hourly`` rows of the target hours as they were
    read - the inputs of the weather features, which use hour t only. ``as_of`` pretends
    the forecast is issued at that time, with the latest known load at/before it (for
    backtests); default is now and the real latest actual. For a calendar-day horizon ``model``
    estimates the load hours that are missing; the last item says how many. Without a model
    they raise ``NoDataError``.
    """
    last_actual = db.latest_timestamp(engine, db.LoadActual, source=SOURCE_SMARD)
    if last_actual is None:
        raise NoDataError("no actual load in the database - run the ingestion first")
    if as_of is not None:
        last_actual = min(last_actual, db.to_utc(as_of).floor("h"))

    issued = db.to_utc(as_of) if as_of is not None else pd.Timestamp.now(tz="UTC")
    target = target_window(horizon, last_actual, issued, hours)
    hist_start = last_actual - pd.Timedelta(hours=HISTORY_HOURS)
    history = db.read_load(engine, start=hist_start, end=last_actual)
    if history.empty or history["timestamp_utc"].max() != last_actual:
        raise NoDataError(f"could not read actual load up to {last_actual}")
    history = fill_short_gaps(history, last_actual)
    missing = target[:0]
    if horizon.calendar_day:
        missing = missing_load_hours(pd.DatetimeIndex(history["timestamp_utc"]), target, horizon)
        if len(missing) and model is None:
            raise NoDataError(
                f"{len(missing)} load hour(s) are missing, {missing.min()} -> {missing.max()} "
                f"(latest actual {last_actual})"
            )

    ensure_weather(engine, target, weather_client)
    weather = db.read_table(engine, db.WeatherHourly, start=hist_start, end=target.max())
    weather_avg = national_average(weather)
    if len(missing):
        log.warning(
            "SMARD's load is late or has a gap (newest real load hour: %s): the model estimates "
            "%d missing hour(s), %s -> %s",
            last_actual,
            len(missing),
            missing.min(),
            missing.max(),
        )
        history = estimate_load(history, missing, weather_avg, model)

    # History + the target hours with an unknown target -> same code path as training.
    load = pd.concat(
        [history, pd.DataFrame({"timestamp_utc": target, TARGET: np.nan})], ignore_index=True
    )
    frame = build_feature_frame(load, weather_avg, dropna=False)
    served = frame.loc[target]

    # Every lag the horizon allows must be fully observed (no NaN lags); weather may be NaN.
    lag_cols = lag_columns(served, horizon)
    if served[lag_cols].isna().any().any():
        bad = served[lag_cols].isna().sum()
        raise NoDataError(
            f"gaps longer than {MAX_FILLED_GAP_HOURS}h in recent actual load break lag "
            f"features: {bad[bad > 0].to_dict()}"
        )
    predicted = frame.loc[missing.append(target), list(WEATHER_COLUMNS)]
    n_nan_weather = int(predicted.isna().sum().sum())
    if n_nan_weather:
        log.warning("%d NaN weather values in served features (model handles NaN)", n_nan_weather)
    used = weather[weather["timestamp_utc"].isin(target)].reset_index(drop=True)
    return served, last_actual, used, len(missing)


# --- Forecast ---
def make_day_ahead_forecast(
    engine: Engine,
    model: LoadedModel,
    *,
    weather_client: WeatherClient | None = None,
    hours: int = DAY_AHEAD_HOURS,
    as_of: pd.Timestamp | None = None,
    estimate: bool = True,
) -> ForecastResult:
    """Forecast the champion's horizon; ``hours`` is a choice only for the rolling day-ahead one
    (``target_window``). With ``estimate=False`` late load raises ``NoDataError`` instead of being
    estimated."""
    served, last_actual, weather, estimated_hours = build_serving_features(
        engine,
        weather_client=weather_client,
        horizon=model.horizon,
        hours=hours,
        as_of=as_of,
        model=model if estimate else None,
    )
    pred = predict(model, served)
    horizon = D_PLUS_1_ESTIMATED if estimated_hours else model.horizon.name

    frame = served[model.features].copy()
    frame.insert(0, "forecast_mw", pred)
    issued_at = pd.Timestamp(datetime.now(UTC))
    log.info(
        "%s forecast %s -> %s by %s: mean %.0f MW",
        horizon,
        frame.index.min(),
        frame.index.max(),
        model.version_label,
        pred.mean(),
    )
    return ForecastResult(
        issued_at=issued_at,
        last_actual=last_actual,
        target_start=frame.index.min(),
        target_end=frame.index.max(),
        model_name=model.name,
        model_version=model.version,
        horizon=horizon,
        estimated_hours=estimated_hours,
        features=model.features,
        frame=frame,
        weather=weather,
    )


def store_forecast(engine: Engine, result: ForecastResult) -> int:
    """Store the issue: its rows in ``load_forecast_model`` and the per-city weather it used
    in ``load_forecast_model_weather``, in one transaction. Storing the same result again
    adds no rows; a re-issue (a new ``issued_at``) adds its own. Returns the forecast rows."""
    rows = pd.DataFrame(
        {
            "timestamp_utc": result.frame.index,
            "model_version": result.model_version,
            "model_name": result.model_name,
            "horizon": result.horizon,
            "forecast_mw": result.frame["forecast_mw"].to_numpy(),
            "issued_at": result.issued_at,
        }
    )
    weather = result.weather.rename(columns={"ingested_at": "fetched_at"}).assign(
        issued_at=result.issued_at
    )
    return db.store_issue(engine, rows, weather)
