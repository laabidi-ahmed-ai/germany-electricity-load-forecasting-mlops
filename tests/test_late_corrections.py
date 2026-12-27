"""SMARD's late corrections (offline): the nightly step that reads them, and the results they must
not change: the scores and both backtests.

The world: 500 days of load and official forecast, each hour stored two hours after it, as the
hourly ingest does. A fake SMARD serves the same series as week files. Changing the series there
is a correction, and February 2025 ended about ten weeks before the last hour, which is when
SMARD replaces a month.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import delete
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError

from src.data import db, ingest
from src.data.smard_client import WEEK_TZ, SmardClient, week_end_ms
from src.features.build_features import TARGET, build_features
from src.features.horizons import D_PLUS_1
from src.monitoring import fair_backtest as fb
from src.monitoring import performance as perf
from src.observability import JobMetrics
from tests.conftest import FAST_LGBM, FakeResponse, load_curve
from tests.test_fair_backtest import FAST_BOOT, fake_client
from tests.test_ingest import NOW, bad_row_lines, by_source, make_clients
from tests.test_monitoring import issue

HOUR = pd.Timedelta(hours=1)
START = pd.Timestamp("2024-01-01T00:00Z")
HOURS = pd.date_range(START, periods=500 * 24, freq="h")
LAST = HOURS[-1]  # 2025-05-14 23:00
NIGHT = LAST + pd.Timedelta(hours=3, minutes=20)  # the run of 02:20 UTC, which scans
FEBRUARY = pd.date_range("2025-01-31T23:00Z", "2025-02-28T22:00Z", freq="h")  # in Berlin time
OVERLAP = LAST - ingest.LOAD_OVERLAP  # the first hour every run reads again
REACH = LAST - pd.Timedelta(days=200)
STEP = "smard_corrections"


class FakeSmard:
    """A SMARD that serves its series as week files: change a value, and the next read gets it.

    NaN is an hour without a value. A week in ``missing`` answers HTTP 404, which is final.
    """

    def __init__(self, load: pd.Series, official: pd.Series) -> None:
        self.load = load
        self.series = {"410": load, "411": official}
        self.ms = (load.index - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)
        first = load.index[0].tz_convert(WEEK_TZ).normalize()  # START is a Monday
        self.weeks = [int(first.timestamp() * 1000)]
        while week_end_ms(self.weeks[-1]) <= self.ms[-1]:
            self.weeks.append(week_end_ms(self.weeks[-1]))
        self.missing: set[int] = set()

    def get(self, url: str, params: Any = None, timeout: Any = None) -> FakeResponse:
        *_, filter_id, _region, name = url.split("/")
        if name.startswith("index_"):
            return FakeResponse({"timestamps": self.weeks})
        week = int(name.removesuffix(".json").rsplit("_", 1)[1])
        if week in self.missing:
            return FakeResponse({}, status_code=404)
        inside = (self.ms >= week) & (self.ms < week_end_ms(week))
        values = self.series[filter_id].to_numpy()[inside].tolist()
        points = zip(self.ms[inside].tolist(), values, strict=True)
        return FakeResponse({"series": [[ms, None if v != v else v] for ms, v in points]})

    def week_of(self, hour: pd.Timestamp) -> int:
        return max(week for week in self.weeks if week <= hour.timestamp() * 1000)


@dataclass
class World:
    engine: Engine
    smard: FakeSmard
    clients: ingest.Clients

    def night(self) -> dict[str, ingest.IngestResult]:
        """The run of the 02:00 UTC hour, SMARD's steps only."""
        return by_source(
            ingest.run_incremental(
                self.engine, self.clients, sources=("smard",), now=NIGHT, gap_scan="daily"
            )
        )

    def corrected(self) -> list[pd.Timestamp]:
        """The hours that have more than one value on record."""
        history = db.read_table(self.engine, db.LoadActualRevision)
        values = history.groupby("timestamp_utc").size()
        return list(values.index[values > 1])


def series(noise_mw: float = 0.0, seed: int = 0) -> pd.Series:
    noise = np.random.default_rng(seed).normal(0, noise_mw, len(HOURS))
    return pd.Series(load_curve(len(HOURS)) + noise, index=HOURS)


@pytest.fixture(scope="module")
def stored(tmp_path_factory) -> Path:
    """The world's database, built once: every test works on a copy."""
    path = tmp_path_factory.mktemp("late_corrections") / "world.db"
    engine = db.get_engine(f"sqlite:///{path.as_posix()}")
    db.init_db(engine)
    for table, value, values in (
        (db.LoadActual, "load_mw", series()),
        (db.LoadForecastOfficial, "forecast_mw", series(1_500.0, seed=1)),
    ):
        rows = pd.DataFrame({"timestamp_utc": HOURS, value: values.to_numpy(), "source": "smard"})
        db.store_with_history(engine, table, rows.assign(ingested_at=HOURS + 2 * HOUR))
    live = HOURS[-190 * 24 :]
    db.upsert_dataframe(
        engine, db.LoadForecastModel, issue(live, series(900.0, seed=2)[live].to_numpy())
    )
    engine.dispose()
    return path


@pytest.fixture
def world(stored: Path, tmp_path: Path) -> World:
    shutil.copyfile(stored, tmp_path / "world.db")
    smard = FakeSmard(series(), series(1_500.0, seed=1))
    client = SmardClient(session=smard, base_url="https://smard.test", region="DE")
    engine = db.get_engine(f"sqlite:///{(tmp_path / 'world.db').as_posix()}")
    return World(engine, smard, ingest.Clients(smard=client))


def windows() -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    return ingest.correction_windows(REACH, OVERLAP - HOUR)


# --- What a correction changes, and what it does not ---
def test_a_corrected_month_is_stored_once_and_its_old_values_are_kept(world, caplog) -> None:
    old = world.smard.load[FEBRUARY].copy()
    world.smard.load[FEBRUARY] += 1_200.0
    with caplog.at_level(logging.INFO, logger="src.data.ingest"):
        step = world.night()[STEP]
    assert step.status == "ok" and step.gauges == {"ingest.corrected_hours": len(FEBRUARY)}
    assert step.message == "672 new/changed hours; stored 15 of 15 window(s)"
    assert (step.start, step.end) == (REACH, OVERLAP - HOUR)

    newest = db.read_load(world.engine).set_index("timestamp_utc")["load_mw"]
    np.testing.assert_allclose(newest[FEBRUARY], old + 1_200.0)
    assert newest.drop(FEBRUARY).tolist() == world.smard.load.drop(FEBRUARY).tolist()
    early = db.read_early_load(world.engine).set_index("timestamp_utc")["load_mw"]
    assert early[FEBRUARY].tolist() == old.tolist()
    assert world.corrected() == list(FEBRUARY)

    # one line for each window with changes, and only for those
    lines = [m for m in caplog.messages if m.startswith(f"{STEP}: ") and " hours in " in m]
    changed = [w for w in windows() if w[0] <= FEBRUARY[-1] and w[1] >= FEBRUARY[0]]
    assert len(lines) == len(changed) == 3
    assert sum(int(line.split()[1]) for line in lines) == len(FEBRUARY)

    rows = db.count_rows(world.engine, db.LoadActualRevision)
    again = world.night()[STEP]
    assert again.status == "ok" and again.gauges == {"ingest.corrected_hours": 0}
    assert db.count_rows(world.engine, db.LoadActualRevision) == rows


def results(engine: Engine) -> dict[str, pd.DataFrame]:
    """The live scores over 90 and 180 days, and both backtests over a window with February."""
    live = perf.compute_report(engine, as_of=LAST, windows=(90, 180))
    window = {"days": 100, "as_of": LAST, "params": FAST_LGBM, "horizon": D_PLUS_1}
    plain = perf.backtest_vs_official(engine, **window)
    fair = fb.fair_backtest_vs_official(
        engine, **window, weather_client=fake_client(), n_boot=FAST_BOOT
    )
    alone = {f"official alone, {days} d": m["mae"] for days, m in live.official_only.items()}
    maes = {
        **{f"live model, {w.window_days} d": w.model_mae for w in live.windows},
        **{f"live official, {w.window_days} d": w.official_mae for w in live.windows},
        **alone,
        "backtest model": plain.model_mae,
        "backtest official": plain.official_mae,
    }
    return {
        "MAEs": pd.DataFrame({"mae": maes}),
        "live, per day": live.daily,
        "backtest, per day": plain.daily,
        # the truth (actual_mw), and what one model makes of the inputs
        "fair backtest, per hour": fair.hours,
    }


def test_a_correction_changes_no_score_and_no_backtest_but_the_training_data(
    world, monkeypatch
) -> None:
    frames: list[pd.DataFrame] = []
    split = perf.split_for_backtest

    def spy(frame: pd.DataFrame, *args: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
        frames.append(frame)
        return split(frame, *args)

    monkeypatch.setattr(perf, "split_for_backtest", spy)
    monkeypatch.setattr(fb, "split_for_backtest", spy)
    before, training_before = results(world.engine), build_features(world.engine, output=None)
    assert before["MAEs"]["mae"].notna().all()

    world.smard.load[FEBRUARY] += np.linspace(500.0, 2_500.0, len(FEBRUARY))
    assert world.night()[STEP].changed == len(FEBRUARY)

    for name, frame in results(world.engine).items():
        pd.testing.assert_frame_equal(frame, before[name], check_exact=True, obj=name)
    # both backtests, before and after: the same inputs and the same load to predict
    assert len(frames) == 4
    for frame in frames[1:]:
        pd.testing.assert_frame_equal(frame, frames[0], check_exact=True)

    training = build_features(world.engine, output=None)
    np.testing.assert_allclose(training.loc[FEBRUARY, TARGET], world.smard.load[FEBRUARY])
    two_days_later = FEBRUARY + pd.Timedelta(hours=48)
    np.testing.assert_allclose(
        training.loc[two_days_later, "load_lag_48"], world.smard.load[FEBRUARY]
    )
    outside = training.index < FEBRUARY[0]
    pd.testing.assert_frame_equal(training[outside], training_before[outside])


# --- Which hours the step reads ---
def test_it_reads_200_days_and_stops_where_the_overlap_begins(world) -> None:
    edges = [REACH - HOUR, REACH, OVERLAP - HOUR, OVERLAP]
    world.smard.load[edges] += 500.0
    step = ingest.run_corrections(world.engine, world.clients.smard)
    assert step.changed == 2 and world.corrected() == edges[1:3]
    world.night()  # the normal read begins with the next hour: none is left out in between
    assert world.corrected() == edges[1:]


def test_it_never_reads_before_the_first_stored_hour(world) -> None:
    def keep_the_last(days: int) -> pd.Timestamp:
        first = LAST - pd.Timedelta(days=days)
        with world.engine.begin() as conn:
            for table in (db.LoadActual, db.LoadActualRevision):
                conn.execute(delete(table).where(table.timestamp_utc < first.to_pydatetime()))
        return first

    first = keep_the_last(30)
    step = ingest.run_corrections(world.engine, world.clients.smard)
    assert (step.status, step.changed, step.start) == ("ok", 0, first)
    assert db.earliest_timestamp(world.engine, db.LoadActual) == first

    keep_the_last(1)  # every run reads this one day anyway: nothing is left for the step
    step = ingest.run_corrections(world.engine, world.clients.smard)
    assert (step.status, step.rows) == ("ok", 0)
    assert step.gauges == {"ingest.corrected_hours": 0}


def test_an_empty_database_is_skipped(engine, world) -> None:
    step = ingest.run_corrections(engine, world.clients.smard)
    assert step.status == "skipped" and step.gauges == {}


def test_it_runs_after_the_gap_scan_and_only_with_it(world) -> None:
    def steps(mode: str, hour: int) -> list[str]:
        now = NIGHT.normalize() + pd.Timedelta(hours=hour, minutes=20)
        options = {"sources": ("smard",), "now": now, "gap_scan": mode}
        return [r.source for r in ingest.run_incremental(world.engine, world.clients, **options)]

    normal = ["smard", "smard_forecast"]
    nightly = [*normal, "smard_gaps", "smard_forecast_gaps", STEP]
    assert steps("daily", 2) == steps("now", 13) == nightly
    assert steps("daily", 3) == steps("off", 2) == normal


def test_a_run_for_the_weather_alone_does_not_read_the_load(engine) -> None:
    clients, session = make_clients()
    both = ingest.run_incremental(engine, clients, now=NOW, gap_scan="now")
    assert STEP in by_source(both)
    session.calls.clear()
    weather = ingest.run_incremental(engine, clients, sources=("weather",), now=NOW, gap_scan="now")
    assert STEP not in by_source(weather)
    assert not [url for url, _ in session.calls if "/410/" in url]


def test_the_windows_cover_every_hour_once_and_need_at_most_three_week_files() -> None:
    all_windows = windows()
    read = [pd.date_range(start, end, freq="h") for start, end in reversed(all_windows)]
    assert list(np.concatenate(read)) == list(pd.date_range(REACH, OVERLAP - HOUR, freq="h"))
    assert max(len(hours) for hours in read) == 14 * 24
    assert all_windows[0][1] == OVERLAP - HOUR  # newest first
    assert ingest.correction_windows(LAST, LAST - HOUR) == []

    # every place a window can have in 60 real weeks, both clock changes included
    weeks = [FakeSmard(series(), series()).weeks[0]]
    for _ in range(64):
        weeks.append(week_end_ms(weeks[-1]))
    first_hours = np.arange(weeks[0], weeks[60], 3_600_000)

    def files(span: pd.Timedelta) -> int:
        last_hours = first_hours + span // pd.Timedelta(milliseconds=1)
        first_week = np.searchsorted(weeks, first_hours, side="right")
        last_week = np.searchsorted(weeks, last_hours, side="right")
        return int((last_week - first_week).max()) + 1

    assert 1 + files(ingest.CORRECTIONS_WINDOW) == ingest.SMARD_REQUESTS_PER_CORRECTIONS_WINDOW
    assert files(ingest.CORRECTIONS_WINDOW + HOUR) == 4  # one hour more: a fourth file in spring


# --- Problems: a warning, never a red job, and the rest is stored ---
def no_such_file(world: World, hours: pd.DatetimeIndex, monkeypatch) -> None:
    world.smard.missing = {world.smard.week_of(hours[0])}


def four_bad_values(world: World, hours: pd.DatetimeIndex, monkeypatch) -> None:
    world.smard.load[hours[-4:]] = 0.0


def no_values(world: World, hours: pd.DatetimeIndex, monkeypatch) -> None:
    world.smard.load[hours] = float("nan")


def no_database(world: World, hours: pd.DatetimeIndex, monkeypatch) -> None:
    store = db.store_with_history

    def failing(engine: Engine, model: Any, df: pd.DataFrame) -> tuple[int, int]:
        if model is db.LoadActual and hours[0] in set(df["timestamp_utc"]):
            raise OperationalError("INSERT ...", {}, Exception("connection dropped"))
        return store(engine, model, df)

    monkeypatch.setattr(ingest.db, "store_with_history", failing)


@pytest.mark.parametrize(
    ("problem", "logged"),
    [
        (no_such_file, "returned HTTP 404"),
        (four_bad_values, "4 rows outside [20,000, 90,000] MW"),
        (no_values, "SMARD sent no values for"),
        (no_database, "connection dropped"),
    ],
)
def test_a_window_that_fails_is_a_warning_and_the_others_are_stored(
    world, monkeypatch, caplog, problem, logged
) -> None:
    good = world.smard.load.copy()
    hit, spared = windows()[6], windows()[9]
    lost, kept = hit[0] + 5 * HOUR, spared[0] + 5 * HOUR
    good[[lost, kept]] += 700.0
    world.smard.load[:] = good
    with monkeypatch.context() as patch:
        problem(world, pd.date_range(*hit, freq="h"), patch)
        with caplog.at_level(logging.WARNING, logger="src.data.ingest"):
            done = world.night()
    step = done[STEP]
    assert not any(result.failed for result in done.values())
    assert step.status == "warning" and logged in caplog.text
    assert step.message.startswith("1 new/changed hours; stored 1")
    assert not step.message.endswith("15 of 15 window(s)")
    assert step.gauges == {}  # no 0 and no part of the number: the step did not run through
    assert world.corrected() == [kept]

    world.smard.load[:], world.smard.missing = good, set()  # the next night has the rest
    after = world.night()[STEP]
    assert after.status == "ok" and after.gauges == {"ingest.corrected_hours": 1}
    assert world.corrected() == sorted([lost, kept])


def test_a_used_budget_leaves_the_older_windows_for_the_next_night(world, caplog) -> None:
    new, old = windows()[0][0], windows()[1][1]  # neighbours, on both sides of a window's edge
    world.smard.load[[old, new]] += 500.0
    ticks = iter([0.0, 119.9, 120.0])  # the start, before the first window, before the second
    with caplog.at_level(logging.WARNING, logger="src.data.ingest"):
        step = ingest.run_corrections(world.engine, world.clients.smard, clock=lambda: next(ticks))
    assert step.status == "warning" and step.gauges == {}
    assert step.message == "1 new/changed hours; stored 1 of 15 window(s)"
    assert f"{STEP}: the time budget is used - 14 window(s) left for the next nights" in caplog.text
    assert world.corrected() == [new]
    assert world.night()[STEP].gauges == {"ingest.corrected_hours": 1}
    assert world.corrected() == [old, new]


def test_short_nights_still_read_a_corrected_month_completely(monkeypatch) -> None:
    """SMARD corrects October 2026 on 10 January, when its hours lie in the 5th to 8th newest
    window. Every night has time for only two windows: from any day on, 15 nights must do."""
    october = pd.date_range("2026-09-30T22:00Z", "2026-10-31T22:00Z", freq="h")
    read: list[pd.DatetimeIndex] = []

    def reading(engine: Any, client: Any, start: Any, end: Any, **_: Any) -> ingest.IngestResult:
        read.append(pd.date_range(start, end, freq="h"))
        return ingest.IngestResult(STEP, rows=len(read[-1]))

    monkeypatch.setattr(ingest, "ingest_smard", reading)
    monkeypatch.setattr(ingest.db, "earliest_timestamp", lambda *args, **kwargs: START)
    for first_night in pd.date_range("2027-01-11T01:00Z", periods=14, freq="D"):
        read.clear()
        for latest in pd.date_range(first_night, periods=15, freq="D"):
            monkeypatch.setattr(ingest.db, "latest_timestamp", lambda *_, now=latest, **__: now)
            clock = iter([0.0, 0.0, 60.0, 120.0]).__next__  # the start, then before each window
            step = ingest.run_corrections(None, None, clock=clock)
            newest = latest - ingest.LOAD_OVERLAP - HOUR
            assert len(read) % 2 == 0 and read[-2][-1] == newest  # two, the newest one first
            assert (step.start, step.end) == (latest - ingest.CORRECTIONS_REACH, newest)
        never_read = october.difference(read[0].append(read[1:]))
        assert never_read.empty, f"{len(never_read)} hours, if it starts on {first_night:%d %b}"


def test_the_step_shares_the_budget_of_the_gap_scan(world, monkeypatch) -> None:
    now = [0.0]

    def slow_scan(*args: Any, **kwargs: Any) -> list[ingest.IngestResult]:
        now[0] += 100.0
        return []

    given: list[float] = []

    def corrections(*args: Any, budget_seconds: float) -> ingest.IngestResult:
        given.append(budget_seconds)
        return ingest.IngestResult(STEP)

    monkeypatch.setattr(ingest, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(ingest, "run_gap_scan", slow_scan)
    monkeypatch.setattr(ingest, "run_corrections", corrections)
    world.night()
    assert given == [ingest.GAP_SCAN_BUDGET_SECONDS - 100.0]


@pytest.mark.parametrize("broken", ["earliest_timestamp", "run_gap_scan"])
def test_an_error_before_the_first_window_is_a_warning_too(world, monkeypatch, broken) -> None:
    def crash(*args: Any, **kwargs: Any) -> None:
        raise OperationalError("SELECT ...", {}, Exception("statement timeout"))

    where = ingest if broken == "run_gap_scan" else ingest.db
    monkeypatch.setattr(where, broken, crash)
    done = world.night()
    assert not any(result.failed for result in done.values())
    if broken == "run_gap_scan":  # one step does not block the other
        assert done["gap_scan"].status == "warning" and done[STEP].status == "ok"
    else:
        assert done[STEP].status == "warning" and "statement timeout" in done[STEP].message
        assert done[STEP].gauges == {}


def test_a_single_bad_value_is_left_out_and_the_rest_of_the_month_is_stored(world, caplog) -> None:
    bad, good = FEBRUARY[10:12]
    world.smard.load[bad], world.smard.load[good] = 0.0, 60_123.0
    with caplog.at_level(logging.WARNING):
        step = world.night()[STEP]
    assert step.status == "warning" and step.gauges == {"ingest.corrected_hours": 1}
    assert world.corrected() == [good]
    assert bad_row_lines(caplog) == [
        f"{STEP}: bad row 1 of 1, left out: 2025-02-01 09:00 UTC: load_mw = 0 "
        "(allowed 20000 to 90000)"
    ]


def test_its_requests_use_the_short_retry_policy(world, monkeypatch) -> None:
    import src.data.smard_client as smard_mod

    seen = []
    get_json = smard_mod.get_json

    def recording(session: Any, url: str, params: Any = None, *, policy: Any) -> Any:
        seen.append(policy)
        return get_json(session, url, params, policy=policy)

    monkeypatch.setattr(smard_mod, "get_json", recording)
    ingest.run_corrections(world.engine, world.clients.smard)
    assert set(seen) == {ingest.GAP_SCAN_RETRY}
    assert len(seen) <= len(windows()) * ingest.SMARD_REQUESTS_PER_CORRECTIONS_WINDOW


# --- What Datadog gets ---
def test_the_metric_is_sent_every_night_unless_the_step_did_not_run_through(
    world, monkeypatch
) -> None:
    sent: list[list[dict]] = []
    monkeypatch.setattr(JobMetrics, "flush", lambda self: sent.append(self._series))
    monkeypatch.setattr(ingest, "Clients", lambda: world.clients)

    def night() -> tuple[int, dict[str, float]]:
        args = ["--gap-scan", "now", "--sources", "smard", "--database-url", str(world.engine.url)]
        code = ingest.main(args)
        mine = [s for s in sent[-1] if f"step:{STEP}" in s["tags"]]
        return code, {s["metric"].split(".", 1)[1]: s["points"][0]["value"] for s in mine}

    hours = 200 * 24 - 48
    always = {"ingest.rows": hours, "ingest.step_failed": 0}
    assert night() == (0, {**always, "ingest.corrected_hours": 0})
    world.smard.load[FEBRUARY] += 1_000.0
    assert night() == (0, {**always, "ingest.corrected_hours": len(FEBRUARY)})
    world.smard.missing = {world.smard.week_of(FEBRUARY[0])}
    code, metrics = night()
    assert code == 0 and "ingest.corrected_hours" not in metrics
    assert metrics["ingest.step_failed"] == 0 and 0 < metrics["ingest.rows"] < hours
