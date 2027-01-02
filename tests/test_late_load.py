"""Forecasts while SMARD's load is late (offline): the estimates and their limit, the stored label,
the retries of the morning, and the score, the API and the check after a promotion."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete

from src.data import db
from src.features.build_features import TARGET, build_features
from src.features.horizons import D_PLUS_1, D_PLUS_1_ESTIMATED, DAY_AHEAD
from src.models.registry import LoadedModel
from src.monitoring import metrics
from src.serving import api, batch_forecast, forecast
from src.serving.forecast import (
    HISTORY_HOURS,
    MAX_LEAD_HOURS,
    NoDataError,
    calendar_day_window,
    make_day_ahead_forecast,
    store_forecast,
)
from tests.conftest import fake_loaded_model, load_curve
from tests.test_serving import FakeWeatherClient, _weather_rows

HOUR, DAY = pd.Timedelta(hours=1), pd.Timedelta(days=1)
FEATURES = ["load_lag_48", "load_lag_168", "hour", "is_weekend", "temperature_2m_de_avg"]
# A Thursday morning in winter: the target is all of 26 January, Berlin time.
ISSUE = pd.Timestamp("2024-01-25T05:40Z")
TARGET_DAY = calendar_day_window(pd.Timestamp("2024-01-26"))  # 25 Jan 23:00 to 26 Jan 22:00 UTC
NEWEST = pd.Timestamp("2024-01-25T04:00Z")  # the newest load of a normal morning
DEADLINE = pd.Timestamp("2024-01-25T11:00Z")


class Blend:
    """Uses both load lags, the calendar and the weather, so a wrong input changes the forecast.
    Like an MLflow model, it refuses integer columns that became floats."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert list(X.columns) == FEATURES and len(X)
        assert X["hour"].dtype.kind == X["is_weekend"].dtype.kind == "i"
        lags = 0.6 * X["load_lag_48"] + 0.4 * X["load_lag_168"]
        calendar = 7.0 * X["hour"] - 90.0 * X["is_weekend"]
        return (lags + calendar + 30.0 * X["temperature_2m_de_avg"]).to_numpy()


def champion(**kwargs) -> LoadedModel:
    return fake_loaded_model(
        FEATURES, **{"version": "7", "horizon": D_PLUS_1, "pyfunc": Blend(), **kwargs}
    )


def by_hand(load: pd.Series, temperature: pd.Series, hour: pd.Timestamp, filled: set) -> float:
    """``Blend``'s load of ``hour``, one hour at a time: the real load if there is one, else the
    forecast from the hours 48 and 168 h before. ``filled`` collects the hours without load."""

    def value(t: pd.Timestamp) -> float:
        if t in load.index:
            return load[t]
        filled.add(t)
        return by_hand(load, temperature, t, filled)

    local = hour.tz_convert("Europe/Berlin")
    lags = 0.6 * value(hour - 48 * HOUR) + 0.4 * value(hour - 168 * HOUR)
    calendar = 7.0 * local.hour - 90.0 * (local.dayofweek >= 5)
    return lags + calendar + 30.0 * temperature[hour]


def fill(engine, start: str, days: int) -> None:
    """Load (with its history) and weather for ``days`` days."""
    ts = pd.date_range(start, periods=24 * days, freq="h", tz="UTC")
    load = pd.DataFrame({"timestamp_utc": ts, TARGET: load_curve(len(ts)), "source": "smard"})
    db.store_with_history(engine, db.LoadActual, load)
    db.upsert_dataframe(engine, db.WeatherHourly, _weather_rows(ts, "archive"))


@pytest.fixture
def world(engine):
    """30 days of load and weather, 1 to 30 January 2024."""
    fill(engine, "2024-01-01", 30)
    return engine


def take_load(engine, start, end=None) -> pd.DataFrame:
    """Remove the load of ``[start, end]`` and return it: SMARD has not published it yet."""
    start, end = pd.Timestamp(start), None if end is None else pd.Timestamp(end)
    gone = db.read_table(engine, db.LoadActual, start=start, end=end)
    late = db.LoadActual.timestamp_utc.in_(list(gone["timestamp_utc"]))
    with engine.begin() as conn:
        conn.execute(delete(db.LoadActual).where(late))
    return gone


def check_by_hand(engine, result, issue_target=TARGET_DAY) -> None:
    """The forecast and the number of estimated hours are those of the hand calculation."""
    load = db.read_load(engine).set_index("timestamp_utc")[TARGET]
    weather = db.read_table(engine, db.WeatherHourly)
    temperature = weather.groupby("timestamp_utc")["temperature_2m"].mean()
    filled: set = set()
    expected = [by_hand(load, temperature, t, filled) for t in issue_target]
    assert list(result.frame.index) == list(issue_target)
    np.testing.assert_allclose(result.frame["forecast_mw"], expected, rtol=1e-12)
    assert result.estimated_hours == len(filled)


# --- The estimates ---
@pytest.mark.parametrize("days_late", [1, 2, 3, 4, 5])
def test_late_load_is_estimated_in_steps_of_48_hours(world, caplog, days_late) -> None:
    newest = NEWEST - days_late * DAY
    take_load(world, newest + HOUR)
    tables = (db.LoadActual, db.LoadActualRevision)
    before = [db.read_table(world, t) for t in tables]
    with caplog.at_level(logging.WARNING, logger="src.serving.forecast"):
        result = make_day_ahead_forecast(world, champion(), as_of=ISSUE)

    check_by_hand(world, result)
    # Needed: the day 48 h before the target, and the same hours another 48 h back, and so on.
    first = TARGET_DAY - pd.Timedelta(hours=48)
    needed = [t - k * 2 * DAY for k in range(3) for t in first if t - k * 2 * DAY > newest]
    assert result.estimated_hours == len(needed) > 0
    assert result.horizon == D_PLUS_1_ESTIMATED and result.last_actual == newest
    (line,) = [r.getMessage() for r in caplog.records if "estimates" in r.getMessage()]
    assert f"newest real load hour: {newest}" in line and f" {len(needed)} missing hour" in line
    for table, rows in zip(tables, before, strict=True):  # nothing is written back
        pd.testing.assert_frame_equal(db.read_table(world, table), rows)


def test_the_load_one_week_before_every_target_hour_must_be_real(world) -> None:
    oldest = TARGET_DAY.max() - MAX_LEAD_HOURS * HOUR
    take_load(world, oldest + HOUR)  # just inside: the last target hour still has it
    result = make_day_ahead_forecast(world, champion(), as_of=ISSUE)
    assert result.last_actual == oldest and result.estimated_hours == 3 * 24
    check_by_hand(world, result)

    take_load(world, oldest)  # one hour more, and it is missing
    with pytest.raises(NoDataError, match=r"169h before the last target hour .* 168h limit"):
        make_day_ahead_forecast(world, champion(), as_of=ISSUE)


def test_a_hole_is_estimated_only_if_the_forecast_needs_it(world) -> None:
    full = make_day_ahead_forecast(world, champion(), as_of=ISSUE)
    assert (full.horizon, full.estimated_hours) == ("d_plus_1", 0)

    take_load(world, "2024-01-22T10:00Z", "2024-01-22T15:00Z")  # no input of this forecast
    same = make_day_ahead_forecast(world, champion(), as_of=ISSUE)
    assert (same.horizon, same.estimated_hours) == ("d_plus_1", 0)
    pd.testing.assert_frame_equal(same.frame, full.frame, check_exact=True)

    take_load(world, "2024-01-24T03:00Z", "2024-01-24T05:00Z")  # 3 hours are interpolated
    short = make_day_ahead_forecast(world, champion(), as_of=ISSUE)
    assert (short.horizon, short.estimated_hours) == ("d_plus_1", 0)

    take_load(world, "2024-01-24T06:00Z")  # now 03:00 to 06:00: one hour too long
    fill_back = pd.date_range("2024-01-24T07:00Z", "2024-01-30T23:00Z", freq="h")
    load = pd.DataFrame({"timestamp_utc": fill_back, TARGET: 50_000.0, "source": "smard"})
    db.upsert_dataframe(world, db.LoadActual, load)
    hole = make_day_ahead_forecast(world, champion(), as_of=ISSUE)
    assert (hole.horizon, hole.estimated_hours) == (D_PLUS_1_ESTIMATED, 4)
    assert hole.last_actual == ISSUE.floor("h")
    check_by_hand(world, hole)


def test_a_hole_one_week_before_the_target_stops_the_forecast(world) -> None:
    take_load(world, "2024-01-19T03:00Z", "2024-01-19T06:00Z")
    with pytest.raises(NoDataError, match=r"no load for 4 hour\(s\) .* one week before"):
        make_day_ahead_forecast(world, champion(), as_of=ISSUE)


def test_the_history_reaches_far_enough_back_for_a_long_hole(world) -> None:
    """Load is back this morning after almost three days without. The first hours of the hole need
    the load a week before them, 244 to 241 h before the newest: more than the ten days that
    were read before."""
    take_load(world, "2024-01-22T00:00Z", "2024-01-24T22:00Z")
    take_load(world, NEWEST + HOUR)
    result = make_day_ahead_forecast(world, champion(), as_of=ISSUE)
    assert result.last_actual == NEWEST and result.estimated_hours == 24 + 23
    check_by_hand(world, result)
    assert NEWEST - pd.Timestamp("2024-01-15T00:00Z") == 244 * HOUR < HISTORY_HOURS * HOUR


def test_too_little_history_stops_the_forecast(engine) -> None:
    """The load of 23 January needs 16 January, but the database starts on the 17th."""
    fill(engine, "2024-01-17", 14)
    take_load(engine, "2024-01-23T12:00Z")
    with pytest.raises(NoDataError, match=r"2024-01-16 23:00:00.*needed to estimate"):
        make_day_ahead_forecast(engine, champion(), as_of=ISSUE)


@pytest.mark.parametrize(
    ("day", "hours", "late"),
    [("2024-03-31", 23, 2), ("2024-10-27", 25, 2), ("2024-10-27", 25, 5)],
)
def test_a_clock_change_day_is_estimated_hour_by_hour(engine, day, hours, late) -> None:
    target = calendar_day_window(pd.Timestamp(day))
    issue = pd.Timestamp(day, tz="UTC") - DAY + pd.Timedelta(hours=5, minutes=40)
    fill(engine, f"{issue - 25 * DAY:%Y-%m-%d}", 28)
    take_load(engine, issue.floor("h") - late * DAY)
    result = make_day_ahead_forecast(engine, champion(), as_of=issue)
    assert len(result.frame) == hours and result.horizon == D_PLUS_1_ESTIMATED
    check_by_hand(engine, result, target)


def test_a_rolling_horizon_never_estimates(world) -> None:
    take_load(world, "2024-01-24T10:00Z", "2024-01-24T15:00Z")
    model = champion(horizon=DAY_AHEAD)
    with pytest.raises(NoDataError, match=r"gaps longer than 3h .*load_lag_24"):
        make_day_ahead_forecast(world, model, as_of=ISSUE)


def test_estimates_can_be_switched_off(world) -> None:
    take_load(world, NEWEST - DAY + HOUR)
    client = FakeWeatherClient(ISSUE.normalize())
    with pytest.raises(NoDataError, match=r"load hour\(s\) are missing, 2024-01-24 05:00"):
        make_day_ahead_forecast(
            world, champion(), as_of=ISSUE, estimate=False, weather_client=client
        )
    assert client.calls == []


def test_estimates_go_through_the_leakage_guard_and_must_be_numbers(world) -> None:
    """``load_lag_24`` of an hour to estimate is real or not, but never allowed for D+1."""
    take_load(world, NEWEST - 2 * DAY)
    leaking = fake_loaded_model([*FEATURES, "load_lag_24"], horizon=D_PLUS_1)
    with pytest.raises(ValueError, match=r"needs \['load_lag_24'\]"):
        make_day_ahead_forecast(world, leaking, as_of=ISSUE)

    nan = SimpleNamespace(predict=lambda X: np.full(len(X), np.nan))
    with pytest.raises(RuntimeError, match="non-finite"):
        make_day_ahead_forecast(world, champion(pyfunc=nan), as_of=ISSUE)


def test_missing_weather_of_an_estimated_hour_is_logged_not_raised(world, caplog) -> None:
    take_load(world, NEWEST - 2 * DAY + HOUR)
    first = TARGET_DAY[0] - 48 * HOUR
    with world.begin() as conn:
        conn.execute(delete(db.WeatherHourly).where(db.WeatherHourly.timestamp_utc == first))
    temperature = SimpleNamespace(predict=lambda X: X["load_lag_168"].to_numpy())
    with caplog.at_level(logging.WARNING, logger="src.serving.forecast"):
        result = make_day_ahead_forecast(world, champion(pyfunc=temperature), as_of=ISSUE)
    assert result.estimated_hours == 24
    assert "5 NaN weather values in served features" in caplog.text


# --- No leakage ---
def test_load_after_the_newest_known_hour_never_changes_the_forecast(world, monkeypatch) -> None:
    """The later load is in the table and only the newest known hour is pretended, so a read past
    that hour would show."""
    newest = NEWEST - 3 * DAY
    monkeypatch.setattr(forecast.db, "latest_timestamp", lambda *a, **k: newest)

    def run() -> pd.DataFrame:
        return make_day_ahead_forecast(world, champion(), as_of=ISSUE).frame

    before = run()
    later = db.read_load(world, start=newest + HOUR)
    assert len(later) > 200
    noise = np.random.default_rng(1).uniform(20_000, 90_000, len(later))
    db.upsert_dataframe(world, db.LoadActual, later.assign(load_mw=noise, source="smard"))
    pd.testing.assert_frame_equal(run(), before, check_exact=True)

    # The check has teeth: a change of a known hour that the estimates read does show.
    known = db.read_load(world, start=TARGET_DAY[0] - 216 * HOUR, end=TARGET_DAY[0] - 216 * HOUR)
    db.upsert_dataframe(world, db.LoadActual, known.assign(load_mw=90_000.0, source="smard"))
    assert not run().equals(before)


def test_each_estimate_uses_the_features_of_training(world) -> None:
    """The first estimated hours have only real load behind them: their inputs are the rows that
    training builds for the same hours."""
    training = build_features(world, output=None)
    take_load(world, NEWEST - 2 * DAY + HOUR)
    seen: list[pd.DataFrame] = []

    class Recorder(Blend):
        def predict(self, X: pd.DataFrame) -> np.ndarray:
            seen.append(X)
            return super().predict(X)

    make_day_ahead_forecast(world, champion(pyfunc=Recorder()), as_of=ISSUE)
    estimated, _target = seen
    assert len(estimated) == 24
    pd.testing.assert_frame_equal(
        estimated, training.loc[estimated.index, FEATURES], check_exact=True, check_freq=False
    )


# --- The label ---
def test_an_estimated_forecast_is_stored_scored_and_on_time(world) -> None:
    """Same deadline as d_plus_1, and it counts like any other forecast."""
    later = take_load(world, NEWEST - DAY + HOUR)
    early = make_day_ahead_forecast(world, champion(), as_of=ISSUE)
    early.issued_at = ISSUE
    assert early.deadline_margin_hours == pytest.approx(5 + 20 / 60)
    store_forecast(world, early)
    stored = db.read_table(world, db.LoadForecastModel)
    assert set(stored["horizon"]) == {"d_plus_1_estimated"} and len(stored) == 24

    db.store_with_history(world, db.LoadActual, later)
    hours = pd.DataFrame({"timestamp_utc": TARGET_DAY, "forecast_mw": 50_000.0, "source": "smard"})
    db.upsert_dataframe(world, db.LoadForecastOfficial, hours)

    def score() -> tuple[pd.Series, set]:
        base = metrics.actual_vs_official(world)
        scored = metrics.with_model_forecast(world, base)
        return scored["model_mw"], set(metrics.forecast_status(world, base)["status"])

    forecast_mw, status = score()
    assert forecast_mw.tolist() == early.frame["forecast_mw"].tolist()
    assert status == {metrics.ON_TIME}

    # A normal forecast before the deadline replaces it in the score; a later one does not.
    for issued_at, wins in ((DEADLINE, True), (DEADLINE + pd.Timedelta(minutes=1), False)):
        normal = make_day_ahead_forecast(world, champion(), as_of=ISSUE)
        normal.issued_at = issued_at
        normal.frame["forecast_mw"] = float(issued_at.minute)
        store_forecast(world, normal)
        assert set(score()[0]) == {0.0}, wins


def test_an_estimated_forecast_after_the_deadline_is_late(world) -> None:
    later = take_load(world, NEWEST - DAY + HOUR)
    result = make_day_ahead_forecast(world, champion(), as_of=ISSUE)
    result.issued_at = DEADLINE + HOUR
    assert result.deadline_margin_hours == pytest.approx(-1.0)
    store_forecast(world, result)
    db.store_with_history(world, db.LoadActual, later)
    hours = pd.DataFrame({"timestamp_utc": TARGET_DAY, "forecast_mw": 50_000.0, "source": "smard"})
    db.upsert_dataframe(world, db.LoadForecastOfficial, hours)
    base = metrics.actual_vs_official(world)
    assert set(metrics.forecast_status(world, base)["status"]) == {metrics.LATE}


# --- The retries of the morning ---
class Morning:
    """The forecast job at any time of ``ISSUE``'s day, on a clock that stands still. The load ends
    a day too early until ``publish``."""

    def __init__(self, engine, monkeypatch) -> None:
        self.engine = engine
        self.unpublished = take_load(engine, NEWEST - DAY + HOUR)
        self.times: list[pd.Timestamp] = []
        monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: self.now()))
        clock = SimpleNamespace(now=lambda tz: self.now().to_pydatetime())
        monkeypatch.setattr(forecast, "datetime", clock)
        monkeypatch.setattr(batch_forecast, "load_champion", lambda engine: champion())
        weather = FakeWeatherClient(ISSUE.normalize())
        monkeypatch.setattr(batch_forecast, "WeatherClient", lambda: weather)

    def now(self) -> pd.Timestamp:
        """The next time of the list; the last one stays."""
        return self.times.pop(0) if len(self.times) > 1 else self.times[0]

    def publish(self, until: pd.Timestamp | str) -> None:
        rows = self.unpublished[self.unpublished["timestamp_utc"] <= pd.Timestamp(until)]
        db.store_with_history(self.engine, db.LoadActual, rows)

    def run(self, *times: str, flags: tuple[str, ...] = ("--once-per-day",)) -> list[str]:
        """Start the job at ``times[0]``; return the labels of the issues it stored."""
        self.times = [pd.Timestamp(t, tz="UTC") for t in times]
        before = set(self.issues())
        assert batch_forecast.main(["--database-url", str(self.engine.url), *flags]) == 0
        issues = self.issues()
        return [issues[t] for t in issues if t not in before]

    def issues(self) -> dict[pd.Timestamp, str]:
        rows = db.read_table(self.engine, db.LoadForecastModel)
        return dict(zip(rows["issued_at"], rows["horizon"], strict=True))


@pytest.fixture
def morning(world, monkeypatch) -> Morning:
    return Morning(world, monkeypatch)


def test_a_retry_replaces_the_estimate_as_soon_as_the_load_is_there(morning, capsys) -> None:
    assert morning.run("2024-01-25T05:40") == [D_PLUS_1_ESTIMATED]
    assert "load hours estimated 18" in capsys.readouterr().out

    assert morning.run("2024-01-25T07:40") == []  # still missing: the estimate stays
    assert "already issued" in capsys.readouterr().out
    morning.publish("2024-01-24T18:00Z")
    assert morning.run("2024-01-25T08:40") == []  # some of it came, but not all it needs

    morning.publish(NEWEST)
    assert morning.run("2024-01-25T09:40") == ["d_plus_1"]
    assert "load hours estimated 0" in capsys.readouterr().out
    assert morning.run("2024-01-25T10:40") == []  # a normal one exists: nothing to do
    assert len(morning.issues()) == 2

    latest = db.read_latest_model_forecast(morning.engine)
    assert list(latest["timestamp_utc"]) == list(TARGET_DAY)
    assert morning.run("2024-01-26T05:40") == [D_PLUS_1_ESTIMATED]  # a new day, late load again


@pytest.mark.parametrize(
    ("times", "stored"),
    [
        (("2024-01-25T11:00",), ["d_plus_1"]),  # exactly at the deadline is in time
        (("2024-01-25T11:01",), []),
        (("2024-01-25T23:30",), []),  # midnight in Berlin has passed: "tomorrow" is another day
        (("2024-01-26T04:30",), []),  # a late backup still belongs to the day before
        (("2024-01-25T10:59", "2024-01-25T10:59", "2024-01-25T10:59", "2024-01-25T11:01"), []),
    ],
    ids=["at-the-deadline", "after", "after-midnight", "late-backup", "passed-while-running"],
)
def test_after_the_deadline_the_estimate_stays(morning, times, stored) -> None:
    assert morning.run("2024-01-25T05:40") == [D_PLUS_1_ESTIMATED]
    morning.publish(pd.Timestamp(times[0], tz="UTC") - HOUR)  # enough for a normal forecast
    assert morning.run(*times) == stored


def test_a_normal_forecast_of_today_is_never_replaced(morning) -> None:
    """Also if an estimated one came after it, for example by hand."""
    morning.publish(NEWEST)
    assert morning.run("2024-01-25T05:40") == ["d_plus_1"]
    assert morning.run("2024-01-25T07:40") == []
    take_load(morning.engine, NEWEST - DAY + HOUR)
    assert morning.run("2024-01-25T08:00", flags=()) == [D_PLUS_1_ESTIMATED]
    morning.publish(NEWEST)
    assert morning.run("2024-01-25T09:40") == []


def test_a_run_without_the_guard_always_forecasts(morning) -> None:
    assert morning.run("2024-01-25T05:40", flags=()) == [D_PLUS_1_ESTIMATED]
    assert morning.run("2024-01-25T07:40", flags=()) == [D_PLUS_1_ESTIMATED]
    morning.publish(NEWEST)
    assert morning.run("2024-01-25T09:40", flags=()) == ["d_plus_1"]
    assert morning.run("2024-01-25T12:40", flags=()) == ["d_plus_1"]  # late, kept, not scored
    assert morning.run("2024-01-25T12:50", flags=("--dry-run",)) == []


def test_beyond_the_limit_the_job_still_fails(morning) -> None:
    take_load(morning.engine, "2024-01-19T22:00Z")
    with pytest.raises(NoDataError, match="168h limit of d_plus_1"):
        morning.run("2024-01-25T05:40")
    assert morning.issues() == {}


# --- API ---
def test_the_api_shows_the_label_and_keeps_the_models_horizon(morning) -> None:
    morning.run("2024-01-25T05:40")

    def state() -> api.AppState:
        return api.AppState(
            engine=morning.engine,
            model=champion(),
            weather_client=None,
            started_at=ISSUE.to_pydatetime(),
        )

    with TestClient(api.create_app(state)) as client:
        for path in ("/forecast", "/forecast/latest"):
            body = client.get(path).json()
            assert body["horizon"] == "d_plus_1_estimated", path
            assert body["model"]["horizon"] == "d_plus_1" and len(body["forecast"]) == 24, path
            assert body["last_actual_utc"].startswith("2024-01-24T04:00"), path
