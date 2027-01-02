"""Horizon-aware feature selection, and the deadline by which each horizon's forecast counts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import db
from src.features.build_features import (
    LAG_HOURS,
    WEATHER_COLUMNS,
    build_feature_frame,
    feature_columns,
)
from src.features.horizons import (
    D_PLUS_1,
    D_PLUS_1_ESTIMATED,
    DAY_AHEAD,
    HORIZONS,
    ISSUE_HORIZONS,
    NOWCAST,
    Horizon,
    excluded_features,
    most_recent_load_lag,
    select_features,
    target_days,
)


@pytest.fixture
def frame() -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=24 * 10, freq="h", tz="UTC")
    load = pd.DataFrame({"timestamp_utc": ts, "load_mw": 50_000 + np.arange(len(ts))})
    return build_feature_frame(load)


def test_most_recent_load_lag_parses_the_naming_contract() -> None:
    assert most_recent_load_lag("load_lag_1") == 1
    assert most_recent_load_lag("load_lag_168") == 168
    assert most_recent_load_lag("hour") is None
    assert most_recent_load_lag("temperature_2m_de_avg") is None
    assert most_recent_load_lag("load_mw") is None


def test_day_ahead_keeps_only_lags_of_24h_or_more(frame) -> None:
    kept = select_features(frame.columns, DAY_AHEAD)
    dropped = excluded_features(frame.columns, DAY_AHEAD)

    assert "load_mw" not in kept and "load_mw" not in dropped
    assert {"load_lag_24", "load_lag_48", "load_lag_168"} <= set(kept)
    assert dropped == ["load_lag_1"]
    # Calendar + weather are always available.
    for col in ("hour", "day_of_week", "is_holiday", "hour_sin", "month_cos", *WEATHER_COLUMNS):
        assert col in kept
    assert set(kept) | set(dropped) == set(feature_columns(frame))
    assert not set(kept) & set(dropped)


def test_day_ahead_features_never_use_load_newer_than_24h(frame) -> None:
    for col in select_features(frame.columns, DAY_AHEAD):
        lag = most_recent_load_lag(col)
        assert lag is None or lag >= 24, col


def test_nowcast_uses_the_full_feature_set(frame) -> None:
    assert select_features(frame.columns, NOWCAST) == feature_columns(frame)
    assert excluded_features(frame.columns, NOWCAST) == []
    assert "load_lag_1" in select_features(frame.columns, NOWCAST)


def test_selection_preserves_order_and_is_generic() -> None:
    cols = ["load_mw", "hour", "load_lag_1", "load_lag_24", "x"]
    assert select_features(cols, DAY_AHEAD) == ["hour", "load_lag_24", "x"]
    two_day = Horizon("two_day", min_lag_hours=48)
    assert select_features(["load_lag_24", "load_lag_48", "load_lag_168"], two_day) == [
        "load_lag_48",
        "load_lag_168",
    ]


def test_a_load_column_without_a_rule_is_never_a_model_input() -> None:
    """A new load feature, or one from an old features file, must not count as always known."""
    cols = ["load_lag_168", "load_mean_24", "hour"]
    for horizon in HORIZONS.values():
        assert select_features(cols, horizon) == ["load_lag_168", "hour"]
        assert excluded_features(cols, horizon) == ["load_mean_24"]


def test_registry_and_constants() -> None:
    assert HORIZONS == {"day_ahead": DAY_AHEAD, "d_plus_1": D_PLUS_1, "nowcast": NOWCAST}
    assert DAY_AHEAD.min_lag_hours == 24 and NOWCAST.min_lag_hours == 1
    assert D_PLUS_1.min_lag_hours == 48 and D_PLUS_1.calendar_day
    assert not DAY_AHEAD.calendar_day
    assert min(LAG_HOURS) == 1  # the frame really does contain the nowcast-only lag


def test_the_estimated_label_has_a_deadline_but_is_no_horizon_of_a_model() -> None:
    assert D_PLUS_1_ESTIMATED not in HORIZONS  # so nothing can be trained or registered for it
    assert ISSUE_HORIZONS == {**HORIZONS, "d_plus_1_estimated": D_PLUS_1}
    column = db.LoadForecastModel.__table__.c["horizon"]
    assert all(len(name) <= column.type.length for name in ISSUE_HORIZONS)


def test_calendar_day_d_plus_1_drops_the_24h_lag(frame) -> None:
    """Tomorrow's hours are up to ~44 h after the latest actual: load 24 h ago is unknown."""
    cols = select_features(frame.columns, D_PLUS_1)
    load_cols = [c for c in cols if most_recent_load_lag(c) is not None]
    assert load_cols == ["load_lag_48", "load_lag_168"]
    assert "load_lag_24" in excluded_features(frame.columns, D_PLUS_1)
    assert set(cols) == set(select_features(frame.columns, DAY_AHEAD)) - {"load_lag_24"}


# --- Issue deadline ---
def local_day(day: str) -> pd.DatetimeIndex:
    """Every UTC hour of the Berlin calendar ``day`` (23, 24 or 25 of them)."""
    start = pd.Timestamp(day).tz_localize("Europe/Berlin")
    end = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize("Europe/Berlin")
    return pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")


@pytest.mark.parametrize(
    ("day", "n_hours"), [("2026-03-29", 23), ("2026-07-15", 24), ("2026-10-25", 25)]
)
def test_target_days_are_berlin_days_of_23_24_or_25_hours(day: str, n_hours: int) -> None:
    hours = local_day(day)
    around = hours.union([hours[0] - pd.Timedelta(hours=1), hours[-1] + pd.Timedelta(hours=1)])
    assert list(target_days(around) == pd.Timestamp(day)) == [False, *[True] * n_hours, False]


@pytest.mark.parametrize(
    ("day", "n_hours", "deadline"),
    [
        ("2026-01-15", 24, "2026-01-14T11:00Z"),  # winter: 12:00 CET
        ("2026-07-15", 24, "2026-07-14T10:00Z"),  # summer: 12:00 CEST
        ("2026-03-29", 23, "2026-03-28T11:00Z"),  # spring-forward day; the day before is CET
        ("2026-03-30", 24, "2026-03-29T10:00Z"),  # ... and its own noon is already CEST
        ("2026-10-25", 25, "2026-10-24T10:00Z"),  # fall-back day, repeated 02:00 included
        ("2026-10-26", 24, "2026-10-25T11:00Z"),  # ... and its own noon is already CET
    ],
)
def test_d_plus_1_is_due_at_noon_berlin_the_day_before(
    day: str, n_hours: int, deadline: str
) -> None:
    hours = local_day(day)
    assert len(hours) == n_hours
    assert set(D_PLUS_1.issue_deadline(hours)) == {pd.Timestamp(deadline)}


def test_d_plus_1_deadline_follows_the_berlin_day_not_the_utc_day() -> None:
    """23:00 UTC in winter is already the next Berlin day, so it is due a day later."""
    late_evening = pd.Timestamp("2026-01-14T22:00Z")  # 23:00 Berlin, 14 Jan
    midnight = pd.Timestamp("2026-01-14T23:00Z")  # 00:00 Berlin, 15 Jan
    assert D_PLUS_1.issue_deadline(late_evening) == pd.Timestamp("2026-01-13T11:00Z")
    assert D_PLUS_1.issue_deadline(midnight) == pd.Timestamp("2026-01-14T11:00Z")


def test_issue_deadline_keeps_the_kind_of_its_input() -> None:
    hours = local_day("2026-01-15")
    series = pd.Series(hours, index=range(10, 10 + len(hours)), name="timestamp_utc")
    out = D_PLUS_1.issue_deadline(series)
    assert isinstance(out, pd.Series) and list(out.index) == list(series.index)
    assert out.name == "timestamp_utc" and str(out.dt.tz) == "UTC"
    assert isinstance(D_PLUS_1.issue_deadline(hours), pd.DatetimeIndex)
    assert isinstance(D_PLUS_1.issue_deadline(hours[0]), pd.Timestamp)


@pytest.mark.parametrize("horizon", [DAY_AHEAD, NOWCAST])
def test_rolling_horizons_are_due_at_the_target_hour(horizon: Horizon) -> None:
    hours = local_day("2026-10-25")
    pd.testing.assert_index_equal(horizon.issue_deadline(hours), hours)
    assert horizon.issue_deadline(hours[3]) == hours[3]
