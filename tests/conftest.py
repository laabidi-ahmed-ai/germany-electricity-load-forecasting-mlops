"""Shared fixtures: env isolation, a fake HTTP session, synthetic SMARD/Open-Meteo payloads,
the synthetic load / weather / model stand-ins the modelling tests share, and the checks that
run on SQLite and on Postgres: two runs at the same time, and the early value of an hour.

No unit test here touches the network. Real-network tests live in
``tests/test_integration_network.py`` and carry the ``integration`` marker.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import pytest
import requests
from sqlalchemy.engine import Engine

from config.settings import Settings, get_settings
from src.data import db
from src.features.build_features import TARGET, WEATHER_COLUMNS, build_feature_frame
from src.features.horizons import DAY_AHEAD, Horizon
from src.models.registry import LoadedModel

_ENV_KEYS = [
    "DATABASE_URL",
    "OPEN_METEO_BASE_URL",
    "MLFLOW_TRACKING_URI",
    "SMARD_REGION",
    "DATA_START_DATE",
    "LOG_LEVEL",
    "DD_API_KEY",
    "DD_SITE",
    "GITHUB_ACTIONS",
]


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Never let a developer's real ``.env`` / env vars leak into tests."""
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    # Point pydantic-settings at a non-existent env file for the duration of the test.
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


# --- Fake HTTP ---
@dataclass
class FakeResponse:
    payload: Any
    status_code: int = 200

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)

    def json(self) -> Any:
        return self.payload


@dataclass
class FakeSession:
    """Minimal stand-in for ``requests.Session`` with a URL -> payload routing table.

    Routes can be a payload, a callable ``(url, params) -> payload``, or a list of
    responses consumed in order (to simulate transient failures).
    """

    routes: dict[str, Any] = field(default_factory=dict)
    calls: list[tuple[str, dict[str, Any] | None]] = field(default_factory=list)

    @staticmethod
    def key(url: str, params: dict[str, Any] | None = None) -> str:
        return f"{url}?{urlencode(params)}" if params else url

    def get(self, url: str, params: dict[str, Any] | None = None, timeout: float = 0) -> Any:
        self.calls.append((url, params))
        full = self.key(url, params)
        route = self.routes.get(full, self.routes.get(url))
        if route is None:
            return FakeResponse({"error": f"no fake route for {full}"}, status_code=404)
        if isinstance(route, list):
            item = route.pop(0)
            return item if isinstance(item, FakeResponse) else FakeResponse(item)
        if callable(route):
            return FakeResponse(route(url, params))
        return FakeResponse(route)


# --- Synthetic SMARD data (modelled on the real DST week of 2021-03-28) ---
MS_PER_HOUR = 3_600_000

# Real week-file starts from SMARD around the spring DST switch:
#   Mon 2021-03-22 00:00 CET  = 2021-03-21T23:00Z  (167 hourly points: 23h Sunday)
#   Mon 2021-03-29 00:00 CEST = 2021-03-28T22:00Z  (168 hourly points)
DST_WEEK_STARTS_MS = [1_616_367_600_000, 1_616_968_800_000]
DST_WEEK_LENGTHS = [167, 168]


def smard_value(ts_ms: int) -> float:
    """A plausible German load curve (~55 GW mean, daily cycle)."""
    hour = (ts_ms // MS_PER_HOUR) % 24
    return 55_000 + 10_000 * math.sin((hour - 6) / 24 * 2 * math.pi)


FORECAST_FACTOR = 0.98  # fake official forecast = 98% of the actual load


def smard_week_payload(
    week_start_ms: int, n_points: int, *, null_from: int | None = None, factor: float = 1.0
) -> dict:
    series = []
    for i in range(n_points):
        ts = week_start_ms + i * MS_PER_HOUR
        val = None if (null_from is not None and i >= null_from) else smard_value(ts) * factor
        series.append([ts, val])
    return {"meta_data": None, "series": series}


def smard_routes(
    base_url: str, region: str, weeks: dict[int, int] | None = None, *, null_from: int | None = None
) -> dict[str, Any]:
    """Build fake routes for the SMARD index + weekly files.

    ``weeks`` maps ``week_start_ms -> number_of_points``.
    """
    if weeks is None:
        weeks = dict(zip(DST_WEEK_STARTS_MS, DST_WEEK_LENGTHS, strict=True))
    routes: dict[str, Any] = {}
    # 410 = actual load, 411 = official day-ahead forecast (same weeks, 98% of actual).
    for fid, factor in ((410, 1.0), (411, FORECAST_FACTOR)):
        routes[f"{base_url}/{fid}/{region}/index_hour.json"] = {"timestamps": sorted(weeks)}
        for start, n in weeks.items():
            routes[f"{base_url}/{fid}/{region}/{fid}_{region}_hour_{start}.json"] = (
                smard_week_payload(start, n, null_from=null_from, factor=factor)
            )
    return routes


# --- Synthetic Open-Meteo data ---
def open_meteo_payload(start: str, end: str, *, lat: float = 0.0) -> dict:
    times = pd.date_range(start, end, freq="h", tz="UTC")
    n = len(times)
    hours = np.arange(n)
    return {
        "latitude": lat,
        "longitude": 0.0,
        "timezone": "GMT",
        "hourly_units": {"time": "iso8601", "temperature_2m": "°C"},
        "hourly": {
            "time": [t.strftime("%Y-%m-%dT%H:%M") for t in times],
            "temperature_2m": (10 + lat / 10 + 5 * np.sin(hours / 24 * 2 * np.pi)).tolist(),
            "wind_speed_10m": (12 + np.cos(hours / 24 * 2 * np.pi)).tolist(),
            "shortwave_radiation": np.clip(300 * np.sin(hours / 24 * 2 * np.pi), 0, None).tolist(),
            "cloud_cover": (50 + 20 * np.sin(hours / 48 * 2 * np.pi)).tolist(),
            "relative_humidity_2m": (70 + 10 * np.cos(hours / 24 * 2 * np.pi)).tolist(),
        },
    }


def open_meteo_route(
    start: str, end: str
) -> Callable[[str, dict[str, Any] | None], dict | list[dict]]:
    """Route that returns a payload for [start, end] per requested location, as Open-Meteo
    does: one object for a single location, else a list in request order, each item but
    the first tagged with its ``location_id``."""

    def _route(url: str, params: dict[str, Any] | None) -> dict | list[dict]:
        lats = str(params["latitude"]).split(",") if params else ["0.0"]
        payloads = [open_meteo_payload(start, end, lat=float(lat)) for lat in lats]
        if len(payloads) == 1:
            return payloads[0]
        for location_id, payload in enumerate(payloads[1:], start=1):
            payload["location_id"] = location_id
        return payloads

    return _route


def previous_runs_route(url: str, params: dict[str, Any] | None) -> dict:
    """Fake Previous Runs API: every requested ``<var>_previous_day<N>`` series for the whole
    UTC dates asked for, valued 100 x N + latitude / 100 so offset and city can be read back."""
    assert params is not None
    times = pd.date_range(params["start_date"], f"{params['end_date']}T23:00", freq="h", tz="UTC")
    hourly: dict[str, list] = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in times]}
    for name in params["hourly"].split(","):
        offset = int(name.rsplit("_previous_day", 1)[1])
        hourly[name] = [100.0 * offset + float(params["latitude"]) / 100] * len(times)
    return {"latitude": params["latitude"], "hourly": hourly}


# --- Database ---
@pytest.fixture
def engine(tmp_path) -> Engine:
    eng = db.get_engine(f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    db.init_db(eng)
    return eng


@pytest.fixture
def load_frame() -> pd.DataFrame:
    """A clean 2-week hourly UTC load frame spanning the DST switch."""
    ts = pd.date_range("2021-03-21T23:00Z", periods=335, freq="h")
    values = [smard_value(int(t.timestamp() * 1000)) for t in ts]
    return pd.DataFrame({"timestamp_utc": ts, "load_mw": values})


# --- Two runs that store the same hours at the same time ---
# SQLite (tests/test_db.py) locks the whole file, Postgres (tests/test_migrations.py) only rows.
def check_two_runs_record_a_value_once(engine: Engine, load: pd.DataFrame) -> None:
    """Both store ``load``, the second one while the first is not committed yet: it waits, and
    then finds the values in the history."""
    upsert = db._upsert

    def slow_upsert(conn: Any, model: Any, rows: Any, **kwargs: Any) -> None:
        upsert(conn, model, rows, **kwargs)
        time.sleep(0.2)

    with pytest.MonkeyPatch.context() as patch, ThreadPoolExecutor(2) as pool:
        patch.setattr(db, "_upsert", slow_upsert)
        args = (db.store_with_history, engine, db.LoadActual, load)
        runs = [pool.submit(*args), pool.submit(*args)]
    n = len(load)
    assert sorted(run.result() for run in runs) == [(n, 0), (n, n)]
    assert db.count_rows(engine, db.LoadActualRevision) == n


def check_the_run_that_stores_last_is_the_newest(engine: Engine, load: pd.DataFrame) -> None:
    """One run stops right before it writes ``load_actual``, and another one stores different
    values meanwhile. The first run then stores last: its values must be the newest ones in the
    history too."""
    upsert = db._upsert
    stopped, go_on = threading.Event(), threading.Event()

    def stopping_upsert(conn: Any, model: Any, rows: Any, **kwargs: Any) -> None:
        if model is db.LoadActual and threading.current_thread() is not threading.main_thread():
            stopped.set()
            assert go_on.wait(10)
        upsert(conn, model, rows, **kwargs)

    with pytest.MonkeyPatch.context() as patch, ThreadPoolExecutor(1) as pool:
        patch.setattr(db, "_upsert", stopping_upsert)
        run = pool.submit(db.store_with_history, engine, db.LoadActual, load)
        assert stopped.wait(10)
        time.sleep(0.02)  # on Windows the clock can stand still for 16 ms
        db.store_with_history(engine, db.LoadActual, load.assign(load_mw=load["load_mw"] + 1))
        time.sleep(0.02)
        go_on.set()
    assert run.result() == (len(load), len(load))
    held = db.read_load(engine)
    assert held["load_mw"].tolist() == load["load_mw"].tolist()
    history = db.read_table(engine, db.LoadActualRevision).sort_values("ingested_at")
    newest = history.groupby("timestamp_utc")["load_mw"].last().reset_index()
    pd.testing.assert_frame_equal(newest, held)


# --- The early value of an hour ---
# SQLite (tests/test_db.py) and Postgres (tests/test_migrations.py) compute an age differently.
def check_the_early_load(engine: Engine) -> None:
    """One hour per case of the rule: when each of its values was recorded, and which one is the
    early value. A second source has other values, recorded at the same times."""
    cases = [
        # SMARD changes it on the first day: the last value of the 7 days counts
        ([("2h", 50_000.0), ("20h", 50_100.0)], 50_100.0),
        # ... and corrects it ten weeks later: that does not
        ([("2h", 51_000.0), ("20h", 51_100.0), ("75d", 53_000.0)], 51_100.0),
        # the limit: exactly 7 days is in time, a minute more is not
        ([("2h", 52_000.0), ("7d", 52_200.0)], 52_200.0),
        ([("2h", 53_000.0), ("7d 1min", 53_300.0)], 53_000.0),
        # first stored after 9 days: the earliest value it has
        ([("9d", 54_000.0), ("10d", 54_100.0), ("80d", 55_500.0)], 54_000.0),
    ]
    # Long ago, so every value is older than a row written now; 7 days on, the clocks changed.
    hours = pd.date_range("2025-10-20T10:00Z", periods=len(cases), freq="h")
    for hour, (values, _) in zip(hours, cases, strict=True):
        for delay, load_mw in values:
            for source, extra in (("smard", 0.0), ("other", 7_000.0)):
                row = {"timestamp_utc": hour, "source": source, "load_mw": load_mw + extra}
                frame = pd.DataFrame([{**row, "ingested_at": hour + pd.Timedelta(delay)}])
                assert db.store_with_history(engine, db.LoadActual, frame) == (1, 1)

    early = db.read_early_load(engine)
    assert list(early.columns) == ["timestamp_utc", "load_mw"]
    assert early["timestamp_utc"].tolist() == list(hours)  # one row per hour, in order
    assert early["load_mw"].tolist() == [value for _, value in cases]
    assert db.read_load(engine)["load_mw"].tolist() == [values[-1][1] for values, _ in cases]
    part = db.read_early_load(engine, start=hours[1], end=hours[3])
    pd.testing.assert_frame_equal(part, early.iloc[1:4].reset_index(drop=True))


# --- Synthetic modelling data shared by the model / serving / monitoring tests ---
FAST_LGBM = {"n_estimators": 60, "learning_rate": 0.2, "num_leaves": 15, "min_child_samples": 5}


def load_curve(n_hours: int, *, seed: int = 0, noise: float = 300.0) -> np.ndarray:
    """German-like hourly load (~55 GW): daily + weekly cycle plus Gaussian noise."""
    rng = np.random.default_rng(seed)
    h = np.arange(n_hours)
    return (
        55_000
        + 10_000 * np.sin(2 * np.pi * (h - 6) / 24)
        + 3_000 * np.sin(2 * np.pi * h / 168)
        + rng.normal(0, noise, n_hours)
    )


def random_weather(timestamps: pd.Series, *, seed: int) -> pd.DataFrame:
    """National-average weather columns drawn from N(10, 5) - pure noise for the model."""
    rng = np.random.default_rng(seed)
    weather = pd.DataFrame({"timestamp_utc": timestamps})
    for col in WEATHER_COLUMNS:
        weather[col] = rng.normal(10, 5, len(timestamps))
    return weather


def synthetic_frame(days: int = 45, seed: int = 0) -> pd.DataFrame:
    """Load with daily + weekly cycles and a temperature effect, so a model can learn."""
    ts = pd.date_range("2024-01-01", periods=24 * days, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    h = np.arange(len(ts))
    temp = 5 + 10 * np.sin(2 * np.pi * h / (24 * 30)) + rng.normal(0, 1, len(ts))
    load = (
        55_000
        + 10_000 * np.sin(2 * np.pi * (h - 6) / 24)
        + 3_000 * np.sin(2 * np.pi * h / 168)
        - 300 * temp
        + rng.normal(0, 400, len(ts))
    )
    load_df = pd.DataFrame({"timestamp_utc": ts, TARGET: load})
    weather = pd.DataFrame({"timestamp_utc": ts})
    for col in WEATHER_COLUMNS:
        weather[col] = temp if col.startswith("temperature") else rng.normal(10, 5, len(ts))
    return build_feature_frame(load_df, weather)


# The inputs of v3, in its order. It was trained before the flags for the days around a holiday
# existed, and it must keep working with code that builds them.
V3_FEATURES = [
    "load_lag_48",
    "load_lag_168",
    "hour",
    "day_of_week",
    "month",
    "day_of_year",
    "is_weekend",
    "is_holiday",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    *WEATHER_COLUMNS,
]
FLAGS_AFTER_V3 = [
    "is_bridge_day",
    "is_day_before_holiday",
    "is_day_after_holiday",
    "is_christmas_period",
]


class StubPyfunc:
    """Stands in for an MLflow pyfunc model: last week's load (+ ``bias``)."""

    def __init__(self, bias: float = 0.0) -> None:
        self.bias = bias

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["load_lag_168"].to_numpy() + self.bias


class StrictPyfunc:
    """Passes a frame on to ``pyfunc`` only if it has exactly ``features``, in this order: like
    LightGBM, which reads its inputs by position."""

    def __init__(self, features: list[str], pyfunc: Any) -> None:
        self.features = features
        self.pyfunc = pyfunc

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert list(X.columns) == self.features
        return self.pyfunc.predict(X)


def fake_loaded_model(
    features: list[str],
    *,
    version: str = "1",
    bias: float = 0.0,
    pyfunc: Any = None,
    train_end: pd.Timestamp | None = None,
    horizon: Horizon = DAY_AHEAD,
) -> LoadedModel:
    """A champion as ``registry.load_champion`` would return it, without MLflow."""
    return LoadedModel(
        name="germany-load-day-ahead",
        version=version,
        alias="champion",
        run_id=f"run-{version}",
        features=features,
        horizon=horizon,
        pyfunc=pyfunc if pyfunc is not None else StubPyfunc(bias),
        train_end=train_end,
    )
