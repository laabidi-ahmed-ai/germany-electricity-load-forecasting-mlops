"""End-to-end ingestion tests (backfill + incremental) with fake clients and SQLite, plus the
archive- and forecast-failure rules, the gap scan and the rule for single bad rows."""

from __future__ import annotations

import logging
import time
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import delete, text, update
from sqlalchemy.exc import OperationalError

from src.data import db, ingest
from src.data.smard_client import SmardClient, week_end_ms
from src.data.validation import DataValidationError, find_gaps
from src.data.weather_client import GERMAN_CITIES, WEATHER_VARS, City, WeatherClient
from src.observability import JobMetrics
from tests.conftest import (
    DST_WEEK_STARTS_MS,
    FakeResponse,
    FakeSession,
    open_meteo_route,
    smard_routes,
)

SMARD_BASE = "https://smard.test/app/chart_data"
ARCHIVE = "https://archive.test/v1/archive"
FORECAST_BASE = "https://forecast.test/v1"
FALLBACK = "https://previous-runs.test/v1/forecast"
CITIES = (City("A", 50.0, 8.0), City("B", 52.0, 13.0))


def make_clients(
    *,
    weeks: dict[int, int] | None = None,
    weather_end: str = "2021-04-04T21:00",
    smard_routes_override: dict | None = None,
    cities: tuple[City, ...] = CITIES,
) -> tuple[ingest.Clients, FakeSession]:
    routes = smard_routes_override or smard_routes(SMARD_BASE, "DE", weeks)
    routes[ARCHIVE] = open_meteo_route("2021-03-21T23:00", weather_end)
    routes[f"{FORECAST_BASE}/forecast"] = open_meteo_route("2021-04-03T00:00", "2021-04-07T23:00")
    session = FakeSession(routes=routes)
    clients = ingest.Clients(
        smard=SmardClient(session=session, base_url=SMARD_BASE, region="DE"),
        weather=WeatherClient(
            session=session,
            cities=cities,
            archive_url=ARCHIVE,
            forecast_base_url=FORECAST_BASE,
            previous_runs_url=FALLBACK,
        ),
    )
    return clients, session


def by_source(results: list[ingest.IngestResult]) -> dict[str, ingest.IngestResult]:
    return {r.source: r for r in results}


# --- backfill ---
def test_backfill_loads_smard_and_weather(engine) -> None:
    clients, _ = make_clients()
    results = by_source(ingest.run_backfill(engine, clients, start="2021-03-21", end="2021-04-05"))

    assert results["smard"].status == "ok" and results["smard"].rows == 335
    assert results["smard_forecast"].status == "ok" and results["smard_forecast"].rows == 335
    assert results["weather_archive"].status == "ok"
    assert not any(r.failed for r in results.values())

    load = db.read_load(engine)
    assert len(load) == 335
    assert 50_000 < load["load_mw"].mean() < 60_000
    assert load["timestamp_utc"].min() == pd.Timestamp("2021-03-21T23:00Z")
    # The official day-ahead forecast (SMARD 411) lands in load_forecast_official.
    official = db.read_table(engine, db.LoadForecastOfficial, source="smard")
    assert len(official) == 335
    merged = load.merge(official, on="timestamp_utc")
    np.testing.assert_allclose(merged["forecast_mw"], merged["load_mw"] * 0.98)
    assert db.count_rows(engine, db.WeatherHourly) == 335 * len(CITIES)


def test_backfill_default_start_is_data_start_date(engine, monkeypatch) -> None:
    """With no --start the backfill begins at DATA_START_DATE (2021-03-01)."""
    clients, session = make_clients()
    ingest.run_backfill(engine, clients, sources=("weather",))
    _, params = next(c for c in session.calls if c[0] == ARCHIVE)
    assert params["start_date"] == "2021-03-01"


def test_backfill_is_idempotent(engine) -> None:
    clients, _ = make_clients()
    ingest.run_backfill(engine, clients, start="2021-03-21", end="2021-04-05")
    ingest.run_backfill(engine, clients, start="2021-03-21", end="2021-04-05")
    assert db.count_rows(engine, db.LoadActual) == 335
    assert db.count_rows(engine, db.WeatherHourly) == 335 * len(CITIES)


def test_validation_failure_writes_nothing_and_does_not_block_other_sources(engine) -> None:
    routes = smard_routes(SMARD_BASE, "DE")
    # Corrupt the SMARD data: values 100x too small -> mean load ~550 MW.
    for url, payload in routes.items():
        if "410_DE_hour_" in url:
            payload["series"] = [[t, v / 100 if v else v] for t, v in payload["series"]]
    clients, _ = make_clients(smard_routes_override=routes)

    results = by_source(ingest.run_backfill(engine, clients, start="2021-03-21", end="2021-04-05"))
    assert results["smard"].failed
    assert "validation" in results["smard"].message
    assert results["weather_archive"].status == "ok"
    assert db.count_rows(engine, db.LoadActual) == 0
    assert db.count_rows(engine, db.WeatherHourly) > 0


def test_network_failure_is_contained(engine, monkeypatch) -> None:
    clients, session = make_clients()
    session.routes.pop(f"{SMARD_BASE}/410/DE/index_hour.json")  # -> 404 on every try

    import src.data.smard_client as smard_mod

    original = smard_mod.get_json
    monkeypatch.setattr(
        smard_mod,
        "get_json",
        lambda s, url, params=None, **kw: original(s, url, params, sleep=lambda _: None, **kw),
    )
    results = by_source(ingest.run_backfill(engine, clients, start="2021-03-21", end="2021-04-05"))

    assert results["smard"].failed
    assert results["weather_archive"].status == "ok"


# --- incremental ---
def test_incremental_fetches_only_new_hours_without_duplicates(engine) -> None:
    # Backfill first week only.
    first_week = {DST_WEEK_STARTS_MS[0]: 167}
    clients, _ = make_clients(weeks=first_week, weather_end="2021-03-28T21:00")
    ingest.run_backfill(engine, clients, start="2021-03-21", end="2021-04-05")
    assert db.count_rows(engine, db.LoadActual) == 167
    latest_before = db.latest_timestamp(engine, db.LoadActual, source="smard")

    # Now SMARD has the second week too.
    clients2, session2 = make_clients()
    now = pd.Timestamp("2021-04-05T00:00Z")
    results = by_source(ingest.run_incremental(engine, clients2, now=now))

    assert results["smard"].status == "ok"
    assert results["smard_forecast"].status == "ok"
    assert results["weather_archive"].status == "ok"
    assert results["weather_forecast"].status == "ok"
    assert db.count_rows(engine, db.LoadForecastOfficial, source="smard") == 335
    # the 48 h overlap re-read unchanged values: one revision per hour, no duplicates
    for history in (db.LoadActualRevision, db.LoadForecastOfficialRevision):
        assert db.count_rows(engine, history, source="smard") == 335

    # No duplicates, everything contiguous in UTC.
    load = db.read_load(engine)
    assert len(load) == 335
    assert not load["timestamp_utc"].duplicated().any()
    assert set(load["timestamp_utc"].diff().dropna()) == {pd.Timedelta(hours=1)}

    # The fetch started at latest - 48h (overlap), which reaches back into week 1,
    # so both week files are downloaded - and the overlap produced no duplicates.
    assert results["smard"].start == latest_before - pd.Timedelta(hours=48)
    week_urls = [u for u, _ in session2.calls if "410_DE_hour_" in u]
    assert week_urls == [f"{SMARD_BASE}/410/DE/410_DE_hour_{w}.json" for w in DST_WEEK_STARTS_MS]


def test_incremental_on_empty_db_falls_back_to_full_backfill(engine) -> None:
    clients, session = make_clients()
    results = by_source(
        ingest.run_incremental(engine, clients, now=pd.Timestamp("2021-04-05T00:00Z"))
    )
    assert results["smard"].rows == 335
    _, params = next(c for c in session.calls if c[0] == ARCHIVE)
    assert params["start_date"] == "2021-03-01"


def test_incremental_weather_forecast_does_not_overwrite_archive(engine) -> None:
    clients, _ = make_clients()
    now = pd.Timestamp("2021-04-05T00:00Z")
    ingest.run_incremental(engine, clients, sources=("weather",), now=now)

    w = db.read_table(engine, db.WeatherHourly)
    # Archive covers up to 2021-04-04T21:00; forecast covers 04-03 .. 04-07.
    overlap = w[w["timestamp_utc"] <= pd.Timestamp("2021-04-04T21:00Z")]
    assert (overlap["source"] == "archive").all()
    future = w[w["timestamp_utc"] > pd.Timestamp("2021-04-04T21:00Z")]
    assert (future["source"] == "forecast").all() and len(future) > 0


def test_weather_forecast_reports_whether_the_fallback_host_served(engine) -> None:
    clients, session = make_clients()
    now = pd.Timestamp("2021-04-05T00:00Z")
    first = by_source(ingest.run_incremental(engine, clients, sources=("weather",), now=now))
    assert first["weather_forecast"].gauges["weather.forecast_fallback"] == 0

    # api.open-meteo.com refuses (HTTP 404 is final), the previous-runs host answers.
    session.routes[FALLBACK] = session.routes.pop(f"{FORECAST_BASE}/forecast")
    second = by_source(ingest.run_incremental(engine, clients, sources=("weather",), now=now))
    assert second["weather_forecast"].status == "ok"
    assert second["weather_forecast"].rows == first["weather_forecast"].rows
    assert second["weather_forecast"].gauges["weather.forecast_fallback"] == 1


# --- archive failures: a warning while the stored archive is fresh ---
NOW = pd.Timestamp("2021-04-05T00:00Z")  # the fixture archive ends 2021-04-04T21:00: 3 h old


def seeded_weather(engine) -> tuple[ingest.Clients, FakeSession]:
    clients, session = make_clients()
    ingest.run_incremental(engine, clients, sources=("weather",), now=NOW)
    return clients, session


def test_failed_archive_fetch_is_a_warning_while_the_archive_is_fresh(engine, caplog) -> None:
    clients, session = seeded_weather(engine)
    session.routes.pop(ARCHIVE)  # HTTP 404 from archive-api (final, so no retry waits)
    with caplog.at_level(logging.WARNING, logger="src.data.ingest"):
        results = by_source(ingest.run_incremental(engine, clients, sources=("weather",), now=NOW))

    archive = results["weather_archive"]
    assert archive.status == "warning" and not archive.failed
    assert archive.message.startswith("fetch failed, archive 3.0 h old:")
    assert "warning only" in caplog.text
    assert results["weather_forecast"].status == "ok"
    assert not any(r.failed for r in results.values())


def test_failed_archive_fetch_fails_once_the_archive_is_behind(engine) -> None:
    clients, session = seeded_weather(engine)
    session.routes.pop(ARCHIVE)
    later = NOW + pd.Timedelta(hours=22)  # 25 h after the newest archive hour
    results = by_source(ingest.run_incremental(engine, clients, sources=("weather",), now=later))
    assert results["weather_archive"].failed
    assert "archive 25.0 h old, above the 24 h limit" in results["weather_archive"].message

    at_limit = NOW + pd.Timedelta(hours=21)  # exactly 24 h: still a warning
    results = by_source(ingest.run_incremental(engine, clients, sources=("weather",), now=at_limit))
    assert results["weather_archive"].status == "warning"


def test_failed_archive_fetch_with_no_archive_stored_fails(engine) -> None:
    clients, session = make_clients()
    session.routes.pop(ARCHIVE)
    results = by_source(ingest.run_incremental(engine, clients, sources=("weather",), now=NOW))
    assert results["weather_archive"].failed
    assert "no archive stored" in results["weather_archive"].message


def test_archive_http_500_after_retries_is_a_warning(engine, monkeypatch) -> None:
    import src.data.weather_client as weather_mod

    clients, session = seeded_weather(engine)
    original = weather_mod.get_json
    monkeypatch.setattr(
        weather_mod,
        "get_json",
        lambda s, u, p=None, **kw: original(s, u, p, sleep=lambda _: None, **kw),
    )
    session.routes[ARCHIVE] = [FakeResponse({"error": True}, status_code=500)] * 6
    results = by_source(ingest.run_incremental(engine, clients, sources=("weather",), now=NOW))
    archive = results["weather_archive"]
    assert archive.status == "warning" and archive.error_kind == ingest.ERROR_FETCH
    assert "giving up" in archive.message


def unexpected_answers():
    def no_hourly(url, params):
        return [{"latitude": 50.0}, {"latitude": 52.0, "location_id": 1}]

    def wrong_order(url, params):
        return [{"hourly": {}}, {"hourly": {}, "location_id": 7}]

    return [no_hourly, wrong_order]


@pytest.mark.parametrize("answer", unexpected_answers(), ids=["no-hourly", "location-id"])
def test_an_unexpected_archive_answer_stays_a_failure(engine, answer) -> None:
    """A changed payload is not provider noise: it must not hide as a warning."""
    clients, session = seeded_weather(engine)
    session.routes[ARCHIVE] = answer
    results = by_source(ingest.run_incremental(engine, clients, sources=("weather",), now=NOW))
    assert results["weather_archive"].failed
    assert results["weather_archive"].error_kind == ingest.ERROR_OTHER


def test_an_archive_write_error_stays_a_failure(engine, monkeypatch) -> None:
    clients, _ = seeded_weather(engine)
    original = ingest.db.upsert_dataframe

    def failing_upsert(eng, model, df, **kwargs):
        if model is db.WeatherHourly and (df["source"] == "archive").all():
            raise OperationalError("INSERT ...", {}, Exception("disk full"))
        return original(eng, model, df, **kwargs)

    monkeypatch.setattr(ingest.db, "upsert_dataframe", failing_upsert)
    results = by_source(ingest.run_incremental(engine, clients, sources=("weather",), now=NOW))
    assert results["weather_archive"].failed
    assert results["weather_archive"].error_kind == ingest.ERROR_OTHER


def test_invalid_archive_data_stays_a_failure_even_when_fresh(engine) -> None:
    clients, session = seeded_weather(engine)
    good = session.routes[ARCHIVE]

    def hot(url, params):
        payloads = good(url, params)
        for payload in payloads:
            payload["hourly"]["temperature_2m"] = [99.0] * len(payload["hourly"]["time"])
        return payloads

    session.routes[ARCHIVE] = hot
    results = by_source(ingest.run_incremental(engine, clients, sources=("weather",), now=NOW))
    assert results["weather_archive"].failed
    assert results["weather_archive"].message.startswith("validation: ")


def test_a_forecast_that_does_not_cover_tomorrow_is_refused(engine) -> None:
    clients, _ = make_clients()
    # the fake forecast ends 2021-04-07T23:00; on 04-07 at noon "tomorrow" ends 04-08T21:00Z
    late = pd.Timestamp("2021-04-07T12:00Z")
    results = by_source(ingest.run_incremental(engine, clients, sources=("weather",), now=late))
    assert results["weather_forecast"].failed
    assert "stale or cut off" in results["weather_forecast"].message


# --- forecast fetch failures: a warning while tomorrow is covered (22 Nov follow-up) ---
# After seeded_weather the stored forecast ends 2021-04-07T23:00Z. "Tomorrow" ends at
# 04-07T21:00Z until Berlin midnight (04-06T22:00Z), then at 04-08T21:00Z.
LAST_COVERED = pd.Timestamp("2021-04-06T21:59Z")
FIRST_UNCOVERED = pd.Timestamp("2021-04-06T22:00Z")


def refuse_forecast(session: FakeSession) -> None:
    """Both Open-Meteo forecast hosts answer HTTP 404 (final, so no retry waits)."""
    session.routes.pop(f"{FORECAST_BASE}/forecast")
    session.routes.pop(FALLBACK, None)


def forecast_step(engine, clients, now: pd.Timestamp) -> ingest.IngestResult:
    results = ingest.run_incremental(engine, clients, sources=("weather",), now=now)
    return by_source(results)["weather_forecast"]


def test_failed_forecast_fetch_is_a_warning_while_tomorrow_is_covered(engine, caplog) -> None:
    clients, session = seeded_weather(engine)
    refuse_forecast(session)
    with caplog.at_level(logging.WARNING, logger="src.data.ingest"):
        results = by_source(ingest.run_incremental(engine, clients, sources=("weather",), now=NOW))

    forecast = results["weather_forecast"]
    assert forecast.status == "warning" and not forecast.failed
    assert forecast.error_kind == ingest.ERROR_FETCH
    assert forecast.message.startswith("fetch failed, stored forecast covers 71.0 h:")
    assert "HTTP 404" in forecast.message
    assert "warning only" in caplog.text
    assert results["weather_archive"].status == "ok"
    assert not any(r.failed for r in results.values())


def test_forecast_http_429_on_both_hosts_is_a_warning(engine, monkeypatch) -> None:
    """Ingest #1209 (22 Nov 2026): rate limited on api.open-meteo.com and on the fallback."""
    import src.data.weather_client as weather_mod

    clients, session = seeded_weather(engine)
    original = weather_mod.get_json
    monkeypatch.setattr(
        weather_mod,
        "get_json",
        lambda s, u, p=None, **kw: original(s, u, p, sleep=lambda _: None, **kw),
    )
    limited = [FakeResponse({"error": True}, status_code=429)] * 10
    session.routes[f"{FORECAST_BASE}/forecast"] = list(limited)
    session.routes[FALLBACK] = list(limited)
    forecast = forecast_step(engine, clients, NOW)
    assert forecast.status == "warning" and forecast.error_kind == ingest.ERROR_FETCH
    assert "giving up" in forecast.message
    assert {u for u, _ in session.calls} >= {f"{FORECAST_BASE}/forecast", FALLBACK}


def test_failed_forecast_fetch_fails_once_tomorrow_is_not_covered(engine) -> None:
    clients, session = seeded_weather(engine)
    refuse_forecast(session)
    assert forecast_step(engine, clients, LAST_COVERED).status == "warning"

    late = forecast_step(engine, clients, FIRST_UNCOVERED)  # Berlin midnight: a new tomorrow
    assert late.failed and late.error_kind == ingest.ERROR_FETCH
    assert late.message.startswith(
        "stored forecast ends 2021-04-07 23:00:00+00:00, before the end of tomorrow "
        "2021-04-08 21:00:00+00:00:"
    )


def test_a_stored_forecast_ending_exactly_at_the_end_of_tomorrow_is_enough(engine) -> None:
    clients, session = seeded_weather(engine)
    after = pd.date_range("2021-04-07T22:00Z", "2021-04-07T23:00Z", freq="h")
    drop_hours(engine, db.WeatherHourly, after, source="forecast")
    refuse_forecast(session)
    # the newest stored hour is now 04-07T21:00Z, exactly the end of tomorrow
    assert ingest.forecast_cover(engine, LAST_COVERED) == pd.Timedelta(minutes=23 * 60 + 1)
    assert forecast_step(engine, clients, LAST_COVERED).status == "warning"


def test_failed_forecast_fetch_with_no_forecast_stored_fails(engine) -> None:
    clients, session = make_clients()
    refuse_forecast(session)
    forecast = forecast_step(engine, clients, NOW)
    assert forecast.failed
    assert forecast.message.startswith("no forecast stored, before the end of tomorrow")


def test_an_invalid_forecast_stays_a_failure_while_tomorrow_is_covered(engine) -> None:
    clients, session = seeded_weather(engine)
    good = session.routes[f"{FORECAST_BASE}/forecast"]

    def hot(url, params):
        payloads = good(url, params)
        for payload in payloads:
            payload["hourly"]["temperature_2m"] = [99.0] * len(payload["hourly"]["time"])
        return payloads

    session.routes[f"{FORECAST_BASE}/forecast"] = hot
    forecast = forecast_step(engine, clients, NOW)
    assert forecast.failed and forecast.message.startswith("validation: ")


@pytest.mark.parametrize("answer", unexpected_answers(), ids=["no-hourly", "location-id"])
def test_an_unexpected_forecast_answer_stays_a_failure(engine, answer) -> None:
    """Both hosts send it: the fallback's error is the one raised (``fetch_forecast``)."""
    clients, session = seeded_weather(engine)
    session.routes[f"{FORECAST_BASE}/forecast"] = answer
    session.routes[FALLBACK] = answer
    forecast = forecast_step(engine, clients, NOW)
    assert forecast.failed and forecast.error_kind == ingest.ERROR_OTHER


def test_a_forecast_write_error_stays_a_failure(engine, monkeypatch) -> None:
    clients, _ = seeded_weather(engine)
    original = ingest.db.upsert_dataframe

    def failing_upsert(eng, model, df, **kwargs):
        if model is db.WeatherHourly and (df["source"] == "forecast").all():
            raise OperationalError("INSERT ...", {}, Exception("disk full"))
        return original(eng, model, df, **kwargs)

    monkeypatch.setattr(ingest.db, "upsert_dataframe", failing_upsert)
    forecast = forecast_step(engine, clients, NOW)
    assert forecast.failed and forecast.error_kind == ingest.ERROR_OTHER


def test_cli_exits_0_when_only_a_covered_forecast_fetch_failed(tmp_path, monkeypatch) -> None:
    """main() uses the real clock: store a forecast hour three days from now."""
    clients, session = make_clients()
    url = f"sqlite:///{(tmp_path / 'fc.db').as_posix()}"
    eng = db.get_engine(url)
    ingest.run_backfill(eng, clients, start="2021-03-21", end="2021-04-05", sources=("weather",))
    far = pd.Timestamp.now(tz="UTC").floor("h") + pd.Timedelta(days=3)
    rows = pd.DataFrame(
        {
            "timestamp_utc": [far] * len(CITIES),
            "city": [c.name for c in CITIES],
            "source": "forecast",
            **{var: 10.0 for var in WEATHER_VARS},
        }
    )
    db.upsert_dataframe(eng, db.WeatherHourly, rows, update_where=db.weather_update_where)
    refuse_forecast(session)
    monkeypatch.setattr(ingest, "Clients", lambda: clients)
    assert ingest.main(["--sources", "weather", "--database-url", url]) == 0


def test_end_of_next_local_day_is_dst_aware() -> None:
    summer = ingest.end_of_next_local_day(pd.Timestamp("2021-04-05T00:00Z"))
    assert summer == pd.Timestamp("2021-04-06T21:00Z")  # CEST
    winter = ingest.end_of_next_local_day(pd.Timestamp("2021-01-05T23:30Z"))
    assert winter == pd.Timestamp("2021-01-07T22:00Z")  # already 6 Jan in Berlin (CET)


def test_metrics_report_archive_age_and_no_failure_for_a_warning(engine) -> None:
    seeded_weather(engine)
    results = [
        ingest.IngestResult("weather_archive", status="warning", message="fetch failed"),
        ingest.IngestResult("smard_gaps", gauges={"ingest.gap_hours": 3}),
    ]
    metrics = JobMetrics("ingest")
    ingest.report_metrics(metrics, engine, results)
    series = {(s["metric"], tuple(s["tags"])): s["points"][0]["value"] for s in metrics._series}

    def value(name: str, *tags: str) -> float:
        return series[(f"germany_load.{name}", ("job:ingest", "runner:local", *tags))]

    assert value("ingest.step_failed", "step:weather_archive") == 0
    assert value("ingest.gap_hours", "step:smard_gaps") == 3
    assert value("weather.archive_age_hours") > 24 * 365  # the 2021 archive is old by now
    assert value("weather.forecast_cover_hours") < -24 * 365  # so is the 2021 forecast
    assert metrics.status == "ok"


def test_metrics_report_forecast_cover_and_no_failure_for_a_forecast_warning(engine) -> None:
    clients, session = seeded_weather(engine)
    refuse_forecast(session)
    results = ingest.run_incremental(engine, clients, sources=("weather",), now=NOW)
    metrics = JobMetrics("ingest")
    ingest.report_metrics(metrics, engine, results)
    series = {(s["metric"], tuple(s["tags"])): s["points"][0]["value"] for s in metrics._series}
    base = ("job:ingest", "runner:local")
    assert ("germany_load.weather.forecast_cover_hours", base) in series
    assert series[("germany_load.ingest.step_failed", (*base, "step:weather_forecast"))] == 0
    assert metrics.status == "ok"


def test_no_forecast_cover_metric_without_forecast_rows(engine) -> None:
    metrics = JobMetrics("ingest")
    ingest.report_metrics(metrics, engine, [])
    names = {s["metric"] for s in metrics._series}
    assert "germany_load.weather.forecast_cover_hours" not in names


# --- gap scan: holes older than the overlap window ---
# After the backfill, the latest hour is 2021-04-04T21:00 for load and archive alike: the
# scan looks before 04-02T21:00 (48 h) for load and before 03-28T21:00 (7 d) for weather.
OLD_HOLE = pd.date_range("2021-03-24T05:00Z", periods=3, freq="h")
RECENT_HOLE = pd.date_range("2021-04-04T10:00Z", periods=2, freq="h")  # inside the overlap


def backfilled(engine, **kwargs) -> tuple[ingest.Clients, FakeSession]:
    clients, session = make_clients(**kwargs)
    ingest.run_backfill(engine, clients, start="2021-03-21", end="2021-04-05")
    return clients, session


def drop_hours(engine, model, hours, **filters) -> None:
    with engine.begin() as conn:
        stmt = delete(model).where(model.timestamp_utc.in_([t.to_pydatetime() for t in hours]))
        for col, val in filters.items():
            stmt = stmt.where(getattr(model, col) == val)
        conn.execute(stmt)


def test_gap_scan_refills_holes_older_than_the_overlap(engine) -> None:
    clients, _ = backfilled(engine)
    for model in (db.LoadActual, db.LoadForecastOfficial):
        drop_hours(engine, model, OLD_HOLE)
        drop_hours(engine, model, RECENT_HOLE)
    drop_hours(engine, db.WeatherHourly, OLD_HOLE, city="A")
    # an hour that only has a forecast row is a hole in the archive
    with engine.begin() as conn:
        conn.execute(
            update(db.WeatherHourly)
            .where(db.WeatherHourly.timestamp_utc == pd.Timestamp("2021-03-26T12:00Z"))
            .values(source="forecast")
        )

    results = by_source(ingest.run_gap_scan(engine, clients))

    for step in ("smard_gaps", "smard_forecast_gaps"):
        assert results[step].status == "ok"
        assert results[step].gauges == {"ingest.gap_hours": 3}  # the recent hole is not counted
        assert results[step].message.startswith("1 holes, 3 h older than the overlap")
        assert "re-fetched 1 of 1 window(s)" in results[step].message
    assert results["weather_archive_gaps"].gauges == {"ingest.gap_hours": 4}  # 3 + 1
    assert "re-fetched 1 of 1 window(s)" in results["weather_archive_gaps"].message  # merged

    load = db.read_load(engine)
    assert set(OLD_HOLE) <= set(load["timestamp_utc"])
    assert not set(RECENT_HOLE) & set(load["timestamp_utc"])  # left to the normal run
    official = db.read_table(engine, db.LoadForecastOfficial)
    assert set(OLD_HOLE) <= set(official["timestamp_utc"])
    archive = db.covered_hours(engine, db.WeatherHourly, cities=["A", "B"], source="archive")
    assert len(archive) == 335


def test_gap_scan_on_a_complete_history_fetches_nothing(engine) -> None:
    clients, session = backfilled(engine)
    calls = len(session.calls)
    results = ingest.run_gap_scan(engine, clients)
    assert [r.gauges for r in results] == [{"ingest.gap_hours": 0}] * 3
    assert len(session.calls) == calls


def test_gap_scan_on_an_empty_database_is_skipped(engine) -> None:
    clients, _ = make_clients()
    assert {r.status for r in ingest.run_gap_scan(engine, clients)} == {"skipped"}


def test_holes_the_provider_cannot_fill_are_logged_every_scan(engine, caplog) -> None:
    routes = smard_routes(SMARD_BASE, "DE")
    week = routes[f"{SMARD_BASE}/410/DE/410_DE_hour_{DST_WEEK_STARTS_MS[0]}.json"]["series"]
    hole_ms = {int(t.timestamp() * 1000) for t in OLD_HOLE}
    for point in week:
        if point[0] in hole_ms:
            point[1] = None  # SMARD has no value for these hours
    clients, _ = backfilled(engine, smard_routes_override=routes)

    for _ in range(2):  # the next day's scan finds and logs them again
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="src.data.ingest"):
            results = by_source(ingest.run_gap_scan(engine, clients, sources=("smard",)))
        assert results["smard_gaps"].gauges == {"ingest.gap_hours": 3}
        assert results["smard_gaps"].status == "ok"
        assert "smard_gaps: 3 hour(s) between" in caplog.text
        assert "still missing after re-fetch" in caplog.text


def test_gap_scan_stops_starting_refetches_after_its_budget(engine, caplog) -> None:
    clients, _ = backfilled(engine)
    for model in (db.LoadActual, db.LoadForecastOfficial):
        drop_hours(engine, model, OLD_HOLE)
    ticks = iter([0.0, 0.0, 180.0])  # start, before the 1st re-fetch, before the 2nd
    with caplog.at_level(logging.WARNING, logger="src.data.ingest"):
        results = by_source(
            ingest.run_gap_scan(engine, clients, sources=("smard",), clock=lambda: next(ticks))
        )

    assert "re-fetched 1 of 1 window(s)" in results["smard_gaps"].message
    assert "re-fetched 0 of 1 window(s)" in results["smard_forecast_gaps"].message
    assert "budget is used - 1 re-fetch window(s) left for the next scan" in caplog.text
    official = db.read_table(engine, db.LoadForecastOfficial)
    assert not set(OLD_HOLE) & set(official["timestamp_utc"])  # waits for the next scan


def test_gap_scan_caps_windows_per_table_newest_first(engine, caplog) -> None:
    """Newest first: permanent old holes under the cap cannot starve a newer, fillable one."""
    clients, _ = backfilled(engine)
    later_hole = pd.date_range("2021-03-31T05:00Z", periods=2, freq="h")  # 7 days later
    drop_hours(engine, db.LoadActual, OLD_HOLE.append(later_hole))
    with caplog.at_level(logging.WARNING, logger="src.data.ingest"):
        results = by_source(ingest.run_gap_scan(engine, clients, sources=("smard",), max_windows=1))
    assert results["smard_gaps"].gauges == {"ingest.gap_hours": 5}
    assert "re-fetched 1 of 1 window(s)" in results["smard_gaps"].message
    assert "1 window(s) beyond the cap of 1 left for the next scan" in caplog.text
    load = set(db.read_load(engine)["timestamp_utc"])
    assert set(later_hole) <= load and not set(OLD_HOLE) & load


def test_a_failed_refetch_is_a_warning_and_never_fails_the_job(engine) -> None:
    clients, session = backfilled(engine)
    drop_hours(engine, db.LoadActual, OLD_HOLE)
    session.routes.pop(f"{SMARD_BASE}/410/DE/index_hour.json")  # HTTP 404 (final)
    results = by_source(ingest.run_gap_scan(engine, clients, sources=("smard",)))
    assert results["smard_gaps"].status == "warning" and not results["smard_gaps"].failed


def test_gap_scan_requests_use_the_short_retry_policy(engine, monkeypatch) -> None:
    import src.data.smard_client as smard_mod
    import src.data.weather_client as weather_mod

    clients, _ = backfilled(engine)
    drop_hours(engine, db.LoadActual, OLD_HOLE)
    drop_hours(engine, db.WeatherHourly, OLD_HOLE)
    seen = []
    for mod in (smard_mod, weather_mod):

        def recording(session, url, params=None, *, policy, _original=mod.get_json):
            seen.append(policy)
            return _original(session, url, params, policy=policy)

        monkeypatch.setattr(mod, "get_json", recording)
    ingest.run_gap_scan(engine, clients)
    assert seen and set(seen) == {ingest.GAP_SCAN_RETRY}


def test_gap_scan_weather_refetch_only_warns_on_missing_values(engine, caplog) -> None:
    """An unfillable stretch in the same answer must not reject the fillable hours."""
    clients, session = backfilled(engine)
    drop_hours(engine, db.WeatherHourly, OLD_HOLE)
    good = session.routes[ARCHIVE]
    blank = pd.date_range("2021-03-25T00:00Z", periods=40, freq="h")  # 12 % of the answer
    blank_text = {t.strftime("%Y-%m-%dT%H:%M") for t in blank}

    def patchy(url, params):
        payloads = good(url, params)
        for payload in payloads:
            hourly = payload["hourly"]
            for i, t in enumerate(hourly["time"]):
                if t in blank_text:
                    for var in WEATHER_VARS:
                        hourly[var][i] = None
        return payloads

    session.routes[ARCHIVE] = patchy
    with pytest.raises(DataValidationError, match="missing \\(limit 10%\\)"):
        ingest.ingest_weather_history(engine, clients.weather, OLD_HOLE[0], OLD_HOLE[-1])

    with caplog.at_level(logging.WARNING):
        results = by_source(ingest.run_gap_scan(engine, clients, sources=("weather",)))
    assert results["weather_archive_gaps"].status == "ok"
    archive = db.covered_hours(engine, db.WeatherHourly, cities=["A", "B"], source="archive")
    assert set(OLD_HOLE) <= set(archive)
    assert "11.9% missing" in caplog.text  # still reported, as a warning (40 of 335 h)


def test_split_hole_hours_are_each_counted_once(engine) -> None:
    """A hole split into windows: the split hour is counted by the window it ends."""
    clients, _ = backfilled(engine)
    hole = pd.date_range("2021-03-22T00:00Z", "2021-04-01T23:00Z", freq="h")  # 264 h
    drop_hours(engine, db.LoadActual, hole)
    (source, *_) = ingest.gap_sources(engine, clients, ("smard",))
    (gap,) = find_gaps(pd.Series(db.covered_hours(engine, db.LoadActual, source="smard")))
    windows = ingest.refetch_windows([gap])
    assert len(windows) == 2
    counts = [ingest._missing_hours(engine, source, start, end) for start, end in windows]
    assert sum(counts) == gap.missing_hours == 264


def test_gap_scan_query_errors_are_warnings(engine, monkeypatch) -> None:
    clients, _ = backfilled(engine)

    def broken(*args, **kwargs):
        raise OperationalError("SELECT ...", {}, Exception("statement timeout"))

    monkeypatch.setattr(ingest.db, "covered_hours", broken)
    results = ingest.run_gap_scan(engine, clients)
    assert [r.status for r in results] == ["warning"] * 3
    assert all("statement timeout" in r.message for r in results)


def test_post_refetch_recheck_errors_are_warnings(engine, monkeypatch) -> None:
    clients, _ = backfilled(engine)
    drop_hours(engine, db.LoadActual, OLD_HOLE)

    def broken(*args, **kwargs):
        raise OperationalError("SELECT ...", {}, Exception("connection dropped"))

    monkeypatch.setattr(ingest, "_missing_hours", broken)
    results = by_source(ingest.run_gap_scan(engine, clients, sources=("smard",)))
    assert results["smard_gaps"].status == "warning"
    assert set(OLD_HOLE) <= set(db.read_load(engine)["timestamp_utc"])  # still written


def test_a_crashing_gap_scan_is_a_warning_and_the_run_reports(tmp_path, monkeypatch) -> None:
    """The summary and report_metrics run whatever the scan does; the exit code is 0."""
    clients, _ = make_clients()
    url = f"sqlite:///{(tmp_path / 'scan.db').as_posix()}"
    ingest.run_backfill(db.get_engine(url), clients, start="2021-03-21", end="2021-04-05")

    def crash(*args, **kwargs):
        raise RuntimeError("scan exploded")

    reported = []
    original_report = ingest.report_metrics
    monkeypatch.setattr(ingest, "run_gap_scan", crash)
    monkeypatch.setattr(ingest, "Clients", lambda: clients)
    monkeypatch.setattr(
        ingest,
        "report_metrics",
        lambda m, e, results: (reported.append(results), original_report(m, e, results)),
    )
    rc = ingest.main(["--sources", "smard", "--gap-scan", "now", "--database-url", url])
    assert rc == 0
    (results,) = reported
    scan = by_source(results)["gap_scan"]
    assert scan.status == "warning" and scan.message == "scan exploded"


@pytest.mark.parametrize(
    ("mode", "hour", "scans"),
    [("off", 2, False), ("daily", 2, True), ("daily", 3, False), ("now", 13, True)],
)
def test_gap_scan_modes(engine, mode: str, hour: int, scans: bool) -> None:
    clients, _ = backfilled(engine)
    now = pd.Timestamp(f"2021-04-05T{hour:02d}:30Z")
    steps = {r.source for r in ingest.run_incremental(engine, clients, now=now, gap_scan=mode)}
    assert ("smard_gaps" in steps) is scans
    assert ("weather_archive_gaps" in steps) is scans
    assert ("smard_corrections" in steps) is scans


def test_unknown_gap_scan_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="gap scan mode"):
        ingest.should_scan("hourly", NOW)


def test_refetch_windows_merge_close_holes_and_split_long_ones() -> None:
    t = pd.Timestamp("2021-03-01T00:00Z")
    h = pd.Timedelta(hours=1)
    gap = ingest.Gap
    close = [gap(t, t + 3 * h, 2), gap(t + 50 * h, t + 60 * h, 9)]
    assert ingest.refetch_windows(close) == [(t, t + 60 * h)]
    apart = [gap(t, t + 3 * h, 2), gap(t + 200 * h, t + 202 * h, 1)]
    assert ingest.refetch_windows(apart) == [(t, t + 3 * h), (t + 200 * h, t + 202 * h)]
    long = [gap(t, t + 15 * 24 * h, 359)]  # 15 days -> 6 + 6 + 3
    windows = ingest.refetch_windows(long)
    assert windows == [(t, t + 144 * h), (t + 144 * h, t + 288 * h), (t + 288 * h, t + 360 * h)]
    assert all(end - start <= ingest.GAP_SCAN_WINDOW for start, end in windows)


def test_a_six_day_window_needs_at_most_two_smard_week_files() -> None:
    """Weeks are >= 167 h, so a 144 h window crosses at most one file boundary: with the
    index, ``SMARD_REQUESTS_PER_WINDOW`` requests - what the timing test counts."""
    starts = [DST_WEEK_STARTS_MS[0]]
    for _ in range(60):  # a year of real week starts, both DST switches included
        starts.append(week_end_ms(starts[-1]))
    span = int(ingest.GAP_SCAN_WINDOW.total_seconds() * 1000)
    for lo in range(starts[0], starts[-3], 3_600_000):
        files = [w for w in starts if week_end_ms(w) > lo and w <= lo + span]
        assert 1 + len(files) <= ingest.SMARD_REQUESTS_PER_WINDOW


# --- every value of the load and of the official forecast is kept ---
class Series(NamedTuple):
    """A SMARD series: its ingest step, its filter id and where its values are stored."""

    step: str
    filter_id: int
    table: type[db.Base]
    history: type[db.Base]
    value: str


LOAD = Series("smard", 410, db.LoadActual, db.LoadActualRevision, "load_mw")
OFFICIAL = Series(
    "smard_forecast",
    411,
    db.LoadForecastOfficial,
    db.LoadForecastOfficialRevision,
    "forecast_mw",
)
both_series = pytest.mark.parametrize("series", [LOAD, OFFICIAL], ids=["load", "official"])


def values_of(engine, series: Series, hour: pd.Timestamp) -> tuple[list[float], list[float]]:
    """The value of one hour, and every value its history has for it, oldest first."""
    now = db.read_table(engine, series.table, start=hour, end=hour)
    history = db.read_table(engine, series.history, start=hour, end=hour)
    return now[series.value].tolist(), history.sort_values("ingested_at")[series.value].tolist()


def run_smard(engine, clients: ingest.Clients) -> dict[str, ingest.IngestResult]:
    """One incremental run of SMARD's two steps. It first waits until the clock has moved on
    (on Windows, a tick can take 16 ms), so no two runs share an ``ingested_at``."""
    time.sleep(0.02)
    return by_source(ingest.run_incremental(engine, clients, sources=("smard",), now=NOW))


@both_series
def test_revisions_are_recorded_only_for_new_or_changed_values(engine, series: Series) -> None:
    span = {"start": "2021-03-21", "end": "2021-04-05", "sources": ("smard",)}
    first_week = {DST_WEEK_STARTS_MS[0]: 167}
    clients, _ = make_clients(weeks=first_week)
    results = by_source(ingest.run_backfill(engine, clients, **span))
    assert results[series.step].message == "167 new/changed hours"
    assert db.count_rows(engine, series.history) == 167

    results = by_source(ingest.run_backfill(engine, clients, **span))  # the same values again
    assert results[series.step].message == "0 new/changed hours"
    assert db.count_rows(engine, series.history) == 167

    # SMARD revises one hour of week 1 and publishes week 2.
    clients2, session2 = make_clients()
    hour = pd.Timestamp("2021-03-22T09:00Z")
    ((old,), _) = values_of(engine, series, hour)
    set_smard(session2, series.filter_id, {hour: old + 500.0})
    results = by_source(ingest.run_backfill(engine, clients2, **span))
    assert results[series.step].message == "169 new/changed hours"  # 168 new + 1 changed
    assert db.count_rows(engine, series.history) == 167 + 168 + 1
    # the forecasts and the scores use the latest value; the earlier one is kept
    assert values_of(engine, series, hour) == ([old + 500.0], [old, old + 500.0])


@both_series
def test_a_value_that_goes_back_is_recorded_again(engine, series: Series) -> None:
    """A new value is compared with the latest one recorded, not with any earlier one."""
    clients, session = make_clients()
    hour = pd.Timestamp("2021-04-04T10:00Z")
    a, b = 60_000.0, 60_000.01  # also the smallest change counts
    for value, recorded in ((a, [a]), (a, [a]), (b, [a, b]), (a, [a, b, a]), (a, [a, b, a])):
        set_smard(session, series.filter_id, {hour: value})
        run_smard(engine, clients)
        assert values_of(engine, series, hour) == ([value], recorded)


def test_an_error_in_the_history_leaves_the_load_unchanged(engine) -> None:
    clients, session = make_clients()
    run_smard(engine, clients)
    before = [db.read_table(engine, table) for table in (LOAD.table, LOAD.history)]
    hour = pd.Timestamp("2021-04-04T10:00Z")
    set_smard(session, 410, {hour: 60_123.0})
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TRIGGER disk_full BEFORE INSERT ON load_actual_revision "
                "BEGIN SELECT RAISE(ABORT, 'disk full'); END"
            )
        )
    results = run_smard(engine, clients)
    assert results["smard"].failed and results["smard"].error_kind == ingest.ERROR_OTHER
    assert "disk full" in results["smard"].message
    assert results["smard_forecast"].status == "ok"  # one step does not block the other
    for table, rows in zip((LOAD.table, LOAD.history), before, strict=True):
        pd.testing.assert_frame_equal(db.read_table(engine, table), rows)

    with engine.begin() as conn:
        conn.execute(text("DROP TRIGGER disk_full"))
    run_smard(engine, clients)  # the next run stores the change in both tables
    now, history = values_of(engine, LOAD, hour)
    assert now == [60_123.0] and len(history) == 2


def test_the_gap_scan_writes_the_load_history_too(engine) -> None:
    clients, _ = backfilled(engine)
    for table in (LOAD.table, LOAD.history):
        drop_hours(engine, table, OLD_HOLE)
    ingest.run_gap_scan(engine, clients, sources=("smard",))
    history = db.read_table(engine, LOAD.history)
    assert set(OLD_HOLE) <= set(history["timestamp_utc"])
    assert len(history) == 335  # the hours around the hole were read again, but not recorded


def test_the_load_of_any_moment_can_be_rebuilt_from_its_history(engine) -> None:
    """For a time T: per hour, the newest value recorded up to T is what ``load_actual`` held
    at T. That is what a forecast issued at T had read."""
    clients, session = make_clients(weeks={DST_WEEK_STARTS_MS[0]: 167})
    hours = pd.date_range("2021-03-27T00:00Z", "2021-03-28T21:00Z", freq="h")
    held = []
    for run in range(4):  # each run changes every third hour
        if run == 3:  # SMARD adds the second week, and other hours go back to their first value
            clients, session = make_clients()
        set_smard(session, 410, dict.fromkeys(hours[run % 3 :: 3], 60_000.0 + run))
        assert not run_smard(engine, clients)["smard"].message.startswith("0 ")
        held.append((pd.Timestamp.now(tz="UTC"), db.read_load(engine)))

    history = db.read_table(engine, db.LoadActualRevision).sort_values("ingested_at")
    assert history.groupby("timestamp_utc").size().max() == 3
    for at, load in held:
        known = history[history["ingested_at"] <= at]
        rebuilt = known.groupby("timestamp_utc")["load_mw"].last().reset_index()
        pd.testing.assert_frame_equal(rebuilt, load)


# --- single bad rows are left out ---
# Every hour of the default fake SMARD files (2021-03-21T23:00Z to 2021-04-04T21:00Z).
SMARD_SPAN = {"start": "2021-03-21", "end": "2021-04-05", "sources": ("smard",)}


def set_smard(session: FakeSession, filter_id: int, values: dict[pd.Timestamp, float]) -> None:
    """Change single hours in the fake SMARD week files (410 = load, 411 = official forecast)."""
    by_ms = {int(ts.timestamp() * 1000): value for ts, value in values.items()}
    for url, payload in session.routes.items():
        if f"/{filter_id}_DE_hour_" in url:
            for point in payload["series"]:
                point[1] = by_ms.get(point[0], point[1])


def with_weather(route, city: int, values: dict[str, dict[str, float]]):
    """``route`` with ``{hour: {variable: value}}`` changed for one city (by position)."""

    def changed(url, params):
        payloads = route(url, params)
        hourly = payloads[city]["hourly"]
        for hour, row in values.items():
            for var, value in row.items():
                hourly[var][hourly["time"].index(hour)] = value
        return payloads

    return changed


def bad_row_lines(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if ": bad row " in r.getMessage()]


def smard_hours(n_hours: int, bad: list[float]) -> tuple[ingest.Clients, pd.DatetimeIndex]:
    """Clients whose SMARD answers ``n_hours`` hours; the bad values are the 11th hour onwards."""
    clients, session = make_clients(weeks={DST_WEEK_STARTS_MS[1]: n_hours})
    hours = pd.date_range("2021-03-29T08:00Z", periods=len(bad), freq="h")
    set_smard(session, 410, dict(zip(hours, bad, strict=True)))
    return clients, hours


@pytest.mark.parametrize(
    "bad",
    [[95_000.0], [5_000.0], [0.0], [-5.0], [95_000.0, 5_000.0, 0.0], [5_000.0, 0.0, -5.0]],
)
def test_up_to_three_bad_load_hours_are_left_out_of_48(engine, caplog, bad) -> None:
    clients, hours = smard_hours(48, bad)
    with caplog.at_level(logging.WARNING):
        smard = by_source(ingest.run_backfill(engine, clients, **SMARD_SPAN))["smard"]

    assert smard.status == "warning" and not smard.failed
    left_out = "1 bad row left out" if len(bad) == 1 else "3 bad rows left out"
    assert smard.message == f"{left_out}; {48 - len(bad)} new/changed hours"
    assert smard.gauges == {"ingest.dropped_rows": len(bad)}
    stored = db.read_load(engine)
    assert smard.rows == len(stored) == 48 - len(bad)
    assert not set(hours) & set(stored["timestamp_utc"])  # no row at all, not a 0 or a NULL
    assert bad_row_lines(caplog) == [
        f"smard: bad row {n} of {len(bad)}, left out: 2021-03-29 {7 + n:02d}:00 UTC: "
        f"load_mw = {value:.0f} (allowed 20000 to 90000)"
        for n, value in enumerate(bad, start=1)
    ]


@pytest.mark.parametrize("bad", [[95_000.0, 5_000.0, 0.0, -5.0], [0.0] * 4])
def test_four_bad_load_hours_refuse_all_48(engine, caplog, bad) -> None:
    clients, _ = smard_hours(48, bad)
    with caplog.at_level(logging.WARNING):
        smard = by_source(ingest.run_backfill(engine, clients, **SMARD_SPAN))["smard"]
    assert smard.failed and smard.error_kind == ingest.ERROR_VALIDATION
    assert "4 rows outside [20,000, 90,000] MW" in smard.message
    assert smard.gauges == {}  # nothing stored, nothing to count
    assert db.count_rows(engine, db.LoadActual) == 0
    lines = bad_row_lines(caplog)
    assert len(lines) == 3  # the first three
    assert lines[0].startswith("smard: bad row 1 of 4, batch refused: 2021-03-29 08:00 UTC: load")


@pytest.mark.parametrize(("n_bad", "stored"), [(1, 2_999), (4, 0)])
def test_the_limit_is_the_same_for_a_batch_of_3000_hours(engine, n_bad: int, stored: int) -> None:
    """Below 1 % of the batch, bad values used to be stored: 4 of 3,000 are 0.13 %."""
    clients, _ = smard_hours(3_000, [95_000.0] * n_bad)
    span = {**SMARD_SPAN, "end": "2021-08-01"}  # 3,000 hours from 2021-03-28T22:00Z end in July
    smard = by_source(ingest.run_backfill(engine, clients, **span))["smard"]
    assert smard.failed is (stored == 0)
    load = db.read_load(engine)["load_mw"]
    assert len(load) == stored and not (load > 90_000).any()


def test_an_older_good_value_stays_when_smard_later_sends_a_bad_one(engine) -> None:
    clients, session = make_clients()
    ingest.run_incremental(engine, clients, sources=("smard",), now=NOW)
    before = db.read_load(engine).set_index("timestamp_utc")["load_mw"]

    spoiled, corrected = pd.date_range("2021-04-04T10:00Z", periods=2, freq="h")
    set_smard(session, 410, {spoiled: 95_000.0, corrected: 60_123.0})
    results = by_source(ingest.run_incremental(engine, clients, sources=("smard",), now=NOW))
    assert results["smard"].status == "warning"
    after = db.read_load(engine).set_index("timestamp_utc")["load_mw"]
    assert after[spoiled] == before[spoiled] and len(after) == len(before)
    assert after[corrected] == 60_123.0  # the rest of the batch is stored


def test_a_later_good_value_fills_the_hole_in_a_normal_run(engine) -> None:
    clients, session = make_clients()
    hour = pd.Timestamp("2021-04-04T10:00Z")
    set_smard(session, 410, {hour: 0.0})
    first = by_source(ingest.run_incremental(engine, clients, sources=("smard",), now=NOW))
    assert first["smard"].status == "warning" and first["smard"].rows == 334
    assert hour not in set(db.read_load(engine)["timestamp_utc"])

    set_smard(session, 410, {hour: 60_123.0})
    second = by_source(ingest.run_incremental(engine, clients, sources=("smard",), now=NOW))
    assert second["smard"].status == "ok" and second["smard"].gauges == {"ingest.dropped_rows": 0}
    assert db.read_load(engine).set_index("timestamp_utc")["load_mw"][hour] == 60_123.0


def test_the_gap_scan_leaves_bad_rows_out_and_fills_the_hole_later(engine, caplog) -> None:
    """Older than the overlap, only the scan reads the hour again; its log lines name the scan."""
    clients, session = make_clients()
    hour = OLD_HOLE[0]
    set_smard(session, 410, {hour: 95_000.0})
    ingest.run_backfill(engine, clients, **SMARD_SPAN)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        still_bad = by_source(ingest.run_gap_scan(engine, clients, sources=("smard",)))
    assert still_bad["smard_gaps"].gauges == {"ingest.gap_hours": 1}  # no metric for left-out rows
    assert bad_row_lines(caplog) == [
        "smard_gaps: bad row 1 of 1, left out: 2021-03-24 05:00 UTC: "
        "load_mw = 95000 (allowed 20000 to 90000)"
    ]
    assert "still missing after re-fetch - the provider has no valid value for them" in caplog.text
    assert hour not in set(db.read_load(engine)["timestamp_utc"])

    set_smard(session, 410, {hour: 60_123.0})
    ingest.run_gap_scan(engine, clients, sources=("smard",))
    assert db.read_load(engine).set_index("timestamp_utc")["load_mw"][hour] == 60_123.0
    assert ingest.run_gap_scan(engine, clients)[0].gauges == {"ingest.gap_hours": 0}


@both_series
def test_a_bad_value_leaves_no_trace_in_the_history(engine, series: Series) -> None:
    clients, session = make_clients()
    run_smard(engine, clients)
    spoiled, revised = pd.date_range("2021-04-04T10:00Z", periods=2, freq="h")
    old = values_of(engine, series, spoiled)
    assert len(old[1]) == 1
    set_smard(session, series.filter_id, {spoiled: 95_000.0, revised: 50_123.0})
    step = run_smard(engine, clients)[series.step]
    assert step.status == "warning"
    assert step.message == "1 bad row left out; 1 new/changed hours"
    assert values_of(engine, series, spoiled) == old
    now, history = values_of(engine, series, revised)
    assert now == [50_123.0] and len(history) == 2

    # Four bad hours: the whole batch is refused, the good change in it too.
    before = [db.read_table(engine, table) for table in (series.table, series.history)]
    four = pd.date_range("2021-04-04T05:00Z", periods=4, freq="h")
    set_smard(session, series.filter_id, {spoiled: 50_000.0, **dict.fromkeys(four, 0.0)})
    assert run_smard(engine, clients)[series.step].failed
    for table, rows in zip((series.table, series.history), before, strict=True):
        pd.testing.assert_frame_equal(db.read_table(engine, table), rows)


def weather_row(engine, city: str, hour: str) -> dict:
    ts = pd.Timestamp(f"{hour}Z")
    (row,) = db.read_table(engine, db.WeatherHourly, start=ts, end=ts, city=city).to_dict("records")
    return row


def test_one_bad_radiation_value_does_not_block_the_other_599_rows(engine, caplog) -> None:
    """Ingest #1301, #1772 and #1797 (26 Nov to 15 Dec 2026): one value refused 600 rows."""
    clients, session = make_clients(cities=GERMAN_CITIES)
    first = forecast_step(engine, clients, NOW)
    assert first.status == "ok" and first.rows == 600
    hour, next_hour = "2021-04-06T12:00", "2021-04-06T13:00"
    before = weather_row(engine, "Munich", hour)

    url = f"{FORECAST_BASE}/forecast"
    new_values = {hour: {"shortwave_radiation": 1310.5}, next_hour: {"temperature_2m": 21.5}}
    session.routes[url] = with_weather(session.routes[url], 2, new_values)
    with caplog.at_level(logging.WARNING):
        step = forecast_step(engine, clients, NOW)

    assert step.status == "warning" and step.rows == 599
    assert step.message == "1 bad row left out"
    assert step.gauges == {"ingest.dropped_rows": 1, "weather.forecast_fallback": 0}
    assert bad_row_lines(caplog) == [
        "weather_forecast: bad row 1 of 1, left out: 2021-04-06 12:00 UTC, Munich: "
        "shortwave_radiation = 1310.5 (allowed 0 to 1200)"
    ]
    assert weather_row(engine, "Munich", hour) == before  # untouched, ingested_at included
    assert weather_row(engine, "Munich", next_hour)["temperature_2m"] == 21.5


def test_bad_weather_forecast_rows_are_counted_not_values(engine) -> None:
    clients, session = make_clients(cities=GERMAN_CITIES)
    url = f"{FORECAST_BASE}/forecast"
    good = session.routes[url]
    two_bad_values = {"shortwave_radiation": 1310.5, "relative_humidity_2m": 101.0}
    hours = [f"2021-04-06T{h:02d}:00" for h in range(4)]

    session.routes[url] = with_weather(good, 0, dict.fromkeys(hours[:3], two_bad_values))
    three = forecast_step(engine, clients, NOW)  # six bad values in three rows
    assert three.status == "warning" and three.rows == 597
    stored = db.count_rows(engine, db.WeatherHourly, source="forecast")

    session.routes[url] = with_weather(good, 0, dict.fromkeys(hours, two_bad_values))
    four = forecast_step(engine, clients, NOW)
    assert four.failed
    assert four.message.startswith("validation: 4 shortwave_radiation values outside")
    assert db.count_rows(engine, db.WeatherHourly, source="forecast") == stored


def test_bad_weather_archive_rows_follow_the_same_rule(engine) -> None:
    clients, session = seeded_weather(engine)
    good = session.routes[ARCHIVE]
    hours = [f"2021-04-03T{h:02d}:00" for h in range(4)]
    before = weather_row(engine, "B", hours[0])

    session.routes[ARCHIVE] = with_weather(good, 1, {hours[0]: {"wind_speed_10m": -1.0}})
    results = by_source(ingest.run_incremental(engine, clients, sources=("weather",), now=NOW))
    assert results["weather_archive"].status == "warning"
    assert results["weather_archive"].message == "1 bad row left out"
    assert results["weather_archive"].rows == 335 * len(CITIES) - 1
    assert weather_row(engine, "B", hours[0]) == before
    assert weather_row(engine, "A", hours[0])["ingested_at"] > before["ingested_at"]

    four = {hour: {"wind_speed_10m": -1.0} for hour in hours}
    session.routes[ARCHIVE] = with_weather(good, 1, four)
    results = by_source(ingest.run_incremental(engine, clients, sources=("weather",), now=NOW))
    assert results["weather_archive"].failed  # invalid data is never excused by a fresh archive


def test_cli_reports_left_out_rows_per_step_and_exits_0(tmp_path, monkeypatch) -> None:
    clients, session = make_clients()
    today = pd.Timestamp.now(tz="UTC").floor("D").tz_localize(None)  # main() uses the real clock
    days = [f"{today + pd.Timedelta(days=d):%Y-%m-%d}" for d in (-2, 1, 2)]
    url = f"{FORECAST_BASE}/forecast"
    good = session.routes[url] = open_meteo_route(f"{days[0]}T00:00", f"{days[2]}T23:00")
    sent: list[dict] = []
    monkeypatch.setattr(JobMetrics, "flush", lambda self: sent.append(self._series))
    monkeypatch.setattr(ingest, "Clients", lambda: clients)

    def run() -> tuple[int, dict[str, float]]:
        code = ingest.main(["--database-url", f"sqlite:///{(tmp_path / 'cli.db').as_posix()}"])
        dropped = [s for s in sent[-1] if s["metric"] == "germany_load.ingest.dropped_rows"]
        return code, {s["tags"][-1]: s["points"][0]["value"] for s in dropped}

    steps = ("smard", "smard_forecast", "weather_archive", "weather_forecast")
    none = {f"step:{name}": 0.0 for name in steps}
    assert run() == (0, none)
    session.routes[url] = with_weather(good, 0, {f"{days[1]}T12:00": {"cloud_cover": 101.0}})
    assert run() == (0, {**none, "step:weather_forecast": 1.0})


# --- CLI ---
def test_cli_backfill_smard_only(tmp_path, monkeypatch) -> None:
    clients, _ = make_clients()
    monkeypatch.setattr(ingest, "Clients", lambda: clients)
    url = f"sqlite:///{(tmp_path / 'cli.db').as_posix()}"
    rc = ingest.main(
        [
            "--backfill",
            "--start",
            "2021-03-21",
            "--end",
            "2021-04-05",
            "--sources",
            "smard",
            "--database-url",
            url,
        ]
    )
    assert rc == 0
    eng = db.get_engine(url)
    assert db.count_rows(eng, db.LoadActual, source="smard") == 335
    assert db.count_rows(eng, db.LoadForecastOfficial, source="smard") == 335
    assert db.count_rows(eng, db.WeatherHourly) == 0


def test_cli_rejects_unknown_source(tmp_path) -> None:
    url = f"sqlite:///{(tmp_path / 'cli.db').as_posix()}"
    assert ingest.main(["--sources", "nope", "--database-url", url]) == 2


def test_cli_returns_nonzero_when_a_source_fails(tmp_path, monkeypatch) -> None:
    routes = smard_routes(SMARD_BASE, "DE")
    for url, payload in routes.items():
        if "410_DE_hour_" in url:
            payload["series"] = [[t, v / 100 if v else v] for t, v in payload["series"]]
    clients, _ = make_clients(smard_routes_override=routes)
    monkeypatch.setattr(ingest, "Clients", lambda: clients)
    url = f"sqlite:///{(tmp_path / 'cli.db').as_posix()}"
    rc = ingest.main(
        ["--backfill", "--start", "2021-03-21", "--end", "2021-04-05", "--database-url", url]
    )
    assert rc == 1


def test_summarize_lists_every_result() -> None:
    text = ingest.summarize(
        [
            ingest.IngestResult("smard", rows=5, start=pd.Timestamp("2021-01-01T00:00Z")),
            ingest.IngestResult("weather_forecast", status="skipped", message="no rows"),
        ]
    )
    assert "smard" in text and "weather_forecast" in text and "no rows" in text
