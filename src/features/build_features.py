"""Leakage-safe feature engineering for day-ahead hourly load forecasting.

Input: hourly actual load (``db.read_load``; for the backtests its early values,
``db.read_early_load``) and national-average weather.
Output: one row per hour, indexed by ``timestamp_utc``, with the target ``load_mw``
plus the feature columns listed in ``feature_columns()``.

Leakage rules - every feature for hour t uses only information available strictly
before t:

* Lags ``load_lag_{k}`` = load at t-k hours (k in 1, 24, 48, 168). Computed on a
  complete hourly index, so a lag is always a true time offset, never "k rows ago"
  across a data gap.
* Calendar features come from the Europe/Berlin clock (demand follows local time) and are
  known years ahead. Public holidays are the nationwide German ones only; Bundesland-specific
  days (Fronleichnam, Reformationstag, ...) are deliberately left out. Four flags mark the
  days around them: a bridge day, the day before and the day after a holiday, and the
  Christmas period (22 December to 6 January). A flag is the same for all hours of a Berlin
  day, and it does not depend on how much history the frame holds.
* Weather at hour t is joined as-is (reanalysis in training, a forecast for t at
  serving time - see ``src.features.horizons`` for why that is not leakage).

Which columns a model may use for a given lead time is decided in
``src.features.horizons``, not here. No scaler or other fitted transform lives here
either; if one is ever needed it must be fit on the training split only.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from sqlalchemy.engine import Engine

from config.log import configure_logging
from config.settings import PROJECT_ROOT, get_settings
from src.data import db
from src.data.weather_client import NATIONAL_COLUMNS as WEATHER_COLUMNS
from src.data.weather_client import national_average
from src.features.horizons import LOCAL_TZ, most_recent_load_lag, target_days

log = logging.getLogger(__name__)

TARGET = "load_mw"

LAG_HOURS: tuple[int, ...] = (1, 24, 48, 168)

DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "features.parquet"


# --- Building blocks (each takes a complete hourly UTC index) ---
def complete_hourly_index(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Full hourly UTC range spanning ``index`` (so lags are true time offsets)."""
    if index.tz is None or str(index.tz) != "UTC":
        raise ValueError("index must be tz-aware UTC")
    return pd.date_range(index.min(), index.max(), freq="h", tz="UTC", name="timestamp_utc")


def make_lag_features(load: pd.Series, lags: tuple[int, ...] = LAG_HOURS) -> pd.DataFrame:
    """``load_lag_k`` = value k hours before each row (requires a complete hourly index)."""
    return pd.DataFrame({f"load_lag_{k}": load.shift(k) for k in lags}, index=load.index)


def german_holidays(years: list[int] | range) -> holidays.HolidayBase:
    """Nationwide German public holidays (no Bundesland-specific ones, see module doc)."""
    return holidays.country_holidays("DE", years=list(years))


def make_holiday_flags(days: pd.DatetimeIndex) -> pd.DataFrame:
    """The public-holiday flags of each calendar day in ``days`` (naive midnights), as int8.

    The day before and the day after a holiday are flagged on weekends and holidays too; a
    bridge day is a working day. The holidays must cover the neighbours of the first and the
    last day: 31 December is the day before a holiday of the *next* year, also in a frame that
    ends there.
    """
    one_day = pd.Timedelta(days=1)
    years = range((days.min() - one_day).year, (days.max() + one_day).year + 1)
    holiday_dates = pd.DatetimeIndex(list(german_holidays(years)))

    holiday = days.isin(holiday_dates)
    before = (days + one_day).isin(holiday_dates)
    after = (days - one_day).isin(holiday_dates)
    monday, friday = days.dayofweek == 0, days.dayofweek == 4
    christmas = ((days.month == 12) & (days.day >= 22)) | ((days.month == 1) & (days.day <= 6))
    flags = {
        "is_holiday": holiday,
        "is_bridge_day": ((friday & after) | (monday & before)) & ~holiday,
        "is_day_before_holiday": before,
        "is_day_after_holiday": after,
        "is_christmas_period": christmas,
    }
    return pd.DataFrame(flags, index=days).astype("int8")


def make_calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar features from the *local* (Europe/Berlin) clock + cyclical encodings."""
    local = index.tz_convert(LOCAL_TZ)
    day = target_days(index)
    flags = make_holiday_flags(day.unique())  # once per day, then the same for all its hours

    df = pd.DataFrame(index=index)
    df["hour"] = local.hour
    df["day_of_week"] = local.dayofweek  # 0 = Monday
    df["month"] = local.month
    df["day_of_year"] = local.dayofyear
    df["is_weekend"] = (local.dayofweek >= 5).astype("int8")
    df[list(flags.columns)] = flags.loc[day].to_numpy()

    # Cyclical encodings so 23:00 is next to 00:00, Sunday next to Monday, Dec next to Jan.
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)
    return df


def make_weather_features(
    weather_avg: pd.DataFrame | None, index: pd.DatetimeIndex
) -> pd.DataFrame:
    """Align national-average weather to ``index`` (NaN where no weather is available).

    At serving time these columns are filled from *weather forecasts* for hour t.
    """
    cols = list(WEATHER_COLUMNS)
    if weather_avg is None or weather_avg.empty:
        return pd.DataFrame(np.nan, index=index, columns=cols)
    w = weather_avg.set_index(pd.to_datetime(weather_avg["timestamp_utc"], utc=True))
    return w.reindex(index)[cols]


# --- Assembly ---
def build_feature_frame(
    load: pd.DataFrame,
    weather_avg: pd.DataFrame | None = None,
    *,
    dropna: bool = True,
) -> pd.DataFrame:
    """Assemble the modeling frame from ``[timestamp_utc, load_mw]`` + averaged weather.

    With ``dropna=True`` (training) rows lacking the target or any load lag are
    removed - i.e. the first 168 hours and the hours that lie 1, 24, 48 or 168 h
    after a missing one. Weather NaNs are kept (tree models handle them; the
    serving phase decides how to fill).
    """
    if load.empty:
        raise ValueError("load frame is empty")
    series = (
        load.assign(timestamp_utc=pd.to_datetime(load["timestamp_utc"], utc=True))
        .drop_duplicates("timestamp_utc")
        .set_index("timestamp_utc")[TARGET]
        .astype("float64")
        .sort_index()
    )
    index = complete_hourly_index(series.index)
    series = series.reindex(index)

    parts = [
        series.rename(TARGET).to_frame(),
        make_lag_features(series),
        make_calendar_features(index),
        make_weather_features(weather_avg, index),
    ]
    df = pd.concat(parts, axis=1)
    df.index.name = "timestamp_utc"

    if dropna:
        required = [TARGET, *(c for c in df.columns if most_recent_load_lag(c) is not None)]
        before = len(df)
        df = df.dropna(subset=required)
        log.info(
            "feature frame: %d rows (dropped %d without full history)", len(df), before - len(df)
        )
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Every column except the target."""
    return [c for c in df.columns if c != TARGET]


# --- Time-based splits (never random - a random split leaks future information into the past) ---
def expanding_window_splits(
    df: pd.DataFrame,
    *,
    n_splits: int,
    val_hours: int,
    min_train_hours: int = 24 * 365,
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Expanding-window time-series CV: yields ``(train, val)`` pairs, oldest first.

    The last ``n_splits`` blocks of ``val_hours`` are validation folds; each fold
    trains on *everything* before it.
    """
    idx = df.index
    end = idx.max() + pd.Timedelta(hours=1)
    fold_starts = [end - pd.Timedelta(hours=val_hours * (n_splits - i)) for i in range(n_splits)]
    for start in fold_starts:
        stop = start + pd.Timedelta(hours=val_hours)
        train = df[idx < start]
        val = df[(idx >= start) & (idx < stop)]
        if len(train) < min_train_hours:
            raise ValueError(
                f"fold starting {start} has only {len(train)} training hours (< {min_train_hours})"
            )
        yield train, val


# --- I/O ---
def load_inputs(
    engine: Engine,
    *,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    early_load: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read load + per-city weather from the DB; return (load, national-average weather).

    The load is the newest value of each hour or, with ``early_load``, the early one.
    """
    read_load = db.read_early_load if early_load else db.read_load
    load = read_load(engine, start=start, end=end)
    weather = db.read_table(engine, db.WeatherHourly, start=start, end=end)
    weather_avg = national_average(weather)
    log.info(
        "inputs: %d load rows, %d weather rows -> %d averaged",
        len(load),
        len(weather),
        len(weather_avg),
    )
    return load, weather_avg


def build_features(
    engine: Engine | None = None,
    *,
    start: date | str | pd.Timestamp | None = None,
    end: date | str | pd.Timestamp | None = None,
    output: Path | None = DEFAULT_OUTPUT,
    early_load: bool = False,
) -> pd.DataFrame:
    """Full pipeline: DB -> feature frame (-> parquet if ``output`` is given).

    The load comes at its newest value, which SMARD may have corrected months later. The
    backtests pass ``early_load=True`` (``db.read_early_load``): a live forecast never has the
    corrected values, and they would make a backtest look better without a better model.
    """
    engine = engine or db.get_engine()
    start_ts = db.to_utc(start) if start is not None else db.to_utc(get_settings().data_start_date)
    end_ts = db.to_utc(end) if end is not None else None
    load, weather_avg = load_inputs(engine, start=start_ts, end=end_ts, early_load=early_load)
    df = build_feature_frame(load, weather_avg)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output)
        log.info("saved -> %s (%d rows x %d columns)", output, len(df), df.shape[1])
    return df


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    p = argparse.ArgumentParser(prog="python -m src.features.build_features")
    p.add_argument("--start", default=None, help="YYYY-MM-DD (default DATA_START_DATE)")
    p.add_argument("--end", default=None, help="YYYY-MM-DD (default: everything)")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="parquet path")
    p.add_argument("--no-persist", action="store_true", help="do not write parquet")
    args = p.parse_args(argv)

    df = build_features(
        start=args.start, end=args.end, output=None if args.no_persist else args.output
    )
    log.info("feature columns (%d): %s", len(feature_columns(df)), ", ".join(feature_columns(df)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
