"""Dashboard: read-only queries, metrics, empty-database behaviour and a headless render."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from packaging.requirements import Requirement
from sqlalchemy import delete, update
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError

from config.settings import PROJECT_ROOT
from dashboard import queries as q
from src.data import db
from src.features.horizons import D_PLUS_1, D_PLUS_1_ESTIMATED, DAY_AHEAD, LOCAL_TZ
from src.models.evaluate import compute_metrics

START = pd.Timestamp("2024-01-01T00:00Z")
DAYS = 10
RETRAIN_DETAILS = {
    "decision": {
        "as_of": "2024-01-11T00:00:00+00:00",
        "champion_version": "2",
        "triggered": True,
        "reasons": ["drift"],
        "checks": [
            {"name": "error", "fired": False, "value": 2.1, "threshold": 3.5, "detail": "ok"},
            {"name": "official", "fired": False, "value": -4.0, "threshold": 15.0, "detail": "ok"},
            {
                "name": "drift",
                "fired": True,
                "value": 0.5,
                "threshold": 0.3,
                "detail": "4/8 drifted",
            },
        ],
        "drift": {
            "n_monitored": 2,
            "n_drifted": 1,
            "share_drifted": 0.5,
            "drift_share_threshold": 0.3,
            "dataset_drift": True,
            "prediction_drift": False,
            "target_drift": False,
            "columns": [
                {
                    "column": "load_lag_24",
                    "score": 0.4,
                    "threshold": 0.25,
                    "drifted": True,
                    "method": "w",
                },
                {
                    "column": "temp",
                    "score": 0.1,
                    "threshold": 0.25,
                    "drifted": False,
                    "method": "w",
                },
            ],
            "prediction": {
                "column": "prediction",
                "score": 0.05,
                "threshold": 0.25,
                "drifted": False,
                "method": "w",
            },
            "target": None,
        },
        "drift_error": None,
    },
    "outcome": None,
}


def daily_curve(n: int) -> np.ndarray:
    """A noiseless 24-hour cycle: any day-aligned slice equals the actuals of those hours."""
    hours = np.arange(n)
    return 55_000 + 8_000 * np.sin((hours - 6) / 24 * 2 * np.pi)


V1_LEAD = pd.Timedelta(hours=5, minutes=20)  # issued 05:40 UTC, due 11:00 UTC (winter)
# v2's last issue: the whole Berlin day of 11 Jan (10 Jan 23:00 - 11 Jan 22:00 UTC)
LATEST_TARGET_END = pd.Timestamp("2024-01-11T22:00Z")
# A late re-issue of v1 for Berlin 6 Jan (due 5 Jan 11:00 UTC), stored but never scored
LATE_HOURS = pd.date_range("2024-01-06T00:00Z", "2024-01-06T22:00Z", freq="h")
LATE_ISSUED_AT = pd.Timestamp("2024-01-06T14:00Z")


def issue(
    hours: pd.DatetimeIndex,
    forecast_mw: np.ndarray | float,
    *,
    version: str,
    lead: pd.Timedelta = V1_LEAD,
    issued_at: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """D+1 rows; each Berlin day issued ``lead`` before its deadline unless ``issued_at``."""
    hours = pd.Series(hours)
    return pd.DataFrame(
        {
            "timestamp_utc": hours,
            "model_version": version,
            "model_name": q.MODEL_NAME,
            "horizon": D_PLUS_1.name,
            "forecast_mw": forecast_mw,
            "issued_at": D_PLUS_1.issue_deadline(hours) - lead if issued_at is None else issued_at,
        }
    )


def export_version(engine: Engine, version: str, *, horizon: str, cv_mape: float) -> None:
    db.store_model_artifact(
        engine,
        name=q.MODEL_NAME,
        version=version,
        horizon=horizon,
        features="[]",
        train_start=START.to_pydatetime(),
        train_end=(START + pd.Timedelta(days=5)).to_pydatetime(),
        metrics=json.dumps({"lightgbm_mape_mean": cv_mape, "lightgbm_mae_mean": 1000.0}),
        bundle=b"zip",
        bundle_sha256="0" * 64,
        bundle_bytes=3,
        created_at=datetime(2024, 1, int(version) * 3, tzinfo=UTC),
    )


@pytest.fixture
def seeded(engine: Engine) -> Engine:
    """Ten days of actuals + official forecast, two forecast issues, two model versions, events."""
    ts = pd.date_range(START, periods=24 * DAYS, freq="h", tz="UTC")
    load = daily_curve(len(ts))
    rng = np.random.default_rng(0)
    db.store_with_history(
        engine,
        db.LoadActual,
        pd.DataFrame({"timestamp_utc": ts, "load_mw": load, "source": "smard"}),
    )
    # Official forecast covers one extra day beyond the actuals (published day-ahead).
    ts_off = pd.date_range(START, periods=24 * (DAYS + 1), freq="h", tz="UTC")
    db.upsert_dataframe(
        engine,
        db.LoadForecastOfficial,
        pd.DataFrame(
            {
                "timestamp_utc": ts_off,
                "forecast_mw": daily_curve(len(ts_off)) + rng.normal(0, 1_000, len(ts_off)),
                "source": "smard",
            }
        ),
    )
    # D+1 model forecasts, issued daily before each Berlin day's deadline: v1 on days 3-9
    # at 05:40 UTC, then v2 an hour later on the last 2 days (the later on-time issue wins)
    # and on the not-yet-observed Berlin day after them. A late re-issue is kept, not scored.
    ts_v1 = ts[24 * 3 :]
    db.upsert_dataframe(
        engine,
        db.LoadForecastModel,
        issue(ts_v1, load[24 * 3 :] + 3_000, version="1"),  # deliberately worse than the official
    )
    ts_v2 = pd.date_range(START + pd.Timedelta(days=DAYS - 2), LATEST_TARGET_END, freq="h")
    db.upsert_dataframe(
        engine,
        db.LoadForecastModel,
        issue(
            ts_v2,
            daily_curve(len(ts_v2)) + rng.normal(0, 300, len(ts_v2)),
            version="2",
            lead=V1_LEAD - pd.Timedelta(hours=1),
        ),
    )
    db.upsert_dataframe(
        engine,
        db.LoadForecastModel,
        issue(LATE_HOURS, 99_999.0, version="1", issued_at=LATE_ISSUED_AT),
    )
    export_version(engine, "1", horizon=D_PLUS_1.name, cv_mape=3.1)
    export_version(engine, "2", horizon=D_PLUS_1.name, cv_mape=2.4)
    db.set_champion(engine, q.MODEL_NAME, "2")
    db.insert_monitoring_event(
        engine,
        created_at=datetime(2024, 1, 10, 6, tzinfo=UTC),
        as_of=datetime(2024, 1, 10, tzinfo=UTC),
        kind="check",
        triggered=False,
        model_version="1",
        model_mape_7d=2.5,
        official_mape_7d=2.8,
        drift_share=0.0,
        details=json.dumps(
            {
                "decision": {
                    "checks": [],
                    "drift": None,
                    "performance": {
                        "windows": [
                            {"window_days": 7, "on_time_pct": 98.2},
                            {"window_days": 30, "on_time_pct": 99.6},
                        ]
                    },
                },
                "outcome": None,
            }
        ),
    )
    db.insert_monitoring_event(
        engine,
        created_at=datetime(2024, 1, 11, 6, tzinfo=UTC),
        as_of=datetime(2024, 1, 11, tzinfo=UTC),
        kind="check",
        triggered=True,
        reason="drift",
        model_version="2",
        drift_share=0.5,
        details=json.dumps(RETRAIN_DETAILS),
    )
    db.insert_monitoring_event(
        engine,
        created_at=datetime(2024, 1, 11, 6, 30, tzinfo=UTC),
        as_of=datetime(2024, 1, 11, tzinfo=UTC),
        kind="retrain",
        triggered=True,
        decision="promoted",
        reason="challenger MAE 12% lower",
        model_version="2",
        details=json.dumps(
            {"decision": RETRAIN_DETAILS["decision"], "outcome": {"decision": "promoted"}}
        ),
    )
    return engine


def run_app(engine: Engine, monkeypatch: pytest.MonkeyPatch):
    """The page on ``engine``'s database, rendered without a browser."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DATABASE_URL", str(engine.url))
    at = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def chart(at, index: int) -> dict:
    """The page's ``index``-th chart as Plotly JSON."""
    return json.loads(at.get("plotly_chart")[index].proto.spec)


# --- Headline ---
def test_champion_and_versions(seeded: Engine) -> None:
    champ = q.champion(seeded)
    assert champ is not None
    assert champ["version"] == "2" and champ["is_champion"] and champ["n_versions"] == 2
    assert champ["metrics"]["lightgbm_mape_mean"] == 2.4
    assert champ["promoted_at"] is not None

    versions = q.model_versions(seeded)
    assert list(versions["version"]) == ["2", "1"]  # newest first
    assert list(versions["cv_mape"]) == [2.4, 3.1]
    assert "metrics" not in versions.columns and "bundle" not in versions.columns


def test_coverage(seeded: Engine) -> None:
    cov = q.coverage(seeded)
    assert cov["first_actual"] == START
    assert cov["last_actual"] == START + pd.Timedelta(hours=24 * DAYS - 1)
    assert cov["n_hours"] == 24 * DAYS
    assert cov["completeness_pct"] == 100.0
    assert cov["last_model_forecast"] == LATEST_TARGET_END


def test_coverage_counts_gaps(seeded: Engine) -> None:
    with seeded.begin() as conn:
        conn.execute(
            delete(db.LoadActual).where(
                db.LoadActual.timestamp_utc == (START + pd.Timedelta(hours=50)).to_pydatetime()
            )
        )
    cov = q.coverage(seeded)
    assert cov["n_hours"] == 24 * DAYS - 1
    assert cov["completeness_pct"] == pytest.approx(100 * (24 * DAYS - 1) / (24 * DAYS))


# --- Latest forecast ---
def test_latest_forecast_frame_is_the_latest_issue_with_context(seeded: Engine) -> None:
    frame = q.latest_forecast_frame(seeded, context_hours=48)
    assert len(frame) == 48 + 24  # context + v2's last issue (Berlin 11 Jan)
    window = frame[frame["model_mw"].notna()]
    assert len(window) == 24 and set(window["model_version"]) == {"2"}
    assert window["timestamp_utc"].max() == LATEST_TARGET_END
    assert frame["timestamp_utc"].is_monotonic_increasing
    # Actuals exist for the context and the first forecast hour (10 Jan 23:00 UTC) only.
    assert frame["actual_mw"].notna().sum() == 48 + 1
    assert frame["official_mw"].notna().all()
    assert frame["issued_at"].notna().all()
    assert set(frame["horizon"]) == {D_PLUS_1.name}

    due = q.deadline_status(window)
    assert due == {"deadline": pd.Timestamp("2024-01-10T11:00Z"), "n_hours": 24, "n_on_time": 24}
    late = window.assign(issued_at=pd.Timestamp("2024-01-10T12:00Z"))
    assert q.deadline_status(late)["n_on_time"] == 0


def test_past_forecasts_are_the_scored_ones_and_stop_at_the_forecast_window(
    seeded: Engine,
) -> None:
    only_late = pd.date_range("2024-01-02T23:00Z", "2024-01-03T22:00Z", freq="h")  # due 2 Jan 11:00
    late = issue(only_late, 88_888.0, version="1", issued_at=pd.Timestamp("2024-01-02T12:00Z"))
    db.upsert_dataframe(seeded, db.LoadForecastModel, late)

    frame = q.latest_forecast_frame(seeded, context_hours=24 * 9).set_index("timestamp_utc")
    window = frame.index[frame["model_mw"].notna()]
    past = frame["past_model_mw"]
    # Drawn = scored: the same hours, the same values, whichever version issued them.
    before = window[0] - pd.Timedelta(hours=1)
    scored = aligned_last(seeded, days=30, as_of=before).set_index("timestamp_utc")
    assert set(scored["model_version"]) == {"1", "2"}
    assert past.dropna().to_dict() == scored["model_mw"].to_dict()
    # A late issue is never drawn: not where an on-time one exists, not where it is the only one.
    assert past[only_late].isna().all() and past[LATE_HOURS].notna().all()
    assert not past.isin([88_888.0, 99_999.0]).any()
    # Nothing inside the window, although v1 also forecast its first hour on time.
    issues = q.model_issues(seeded, pd.DataFrame({"timestamp_utc": window}))
    assert set(issues.loc[issues["on_time"], "model_version"]) == {"1", "2"}
    assert past[window].isna().all()


def make_latest_issue_late(engine: Engine) -> pd.DatetimeIndex:
    """A forced re-issue after the auction for Berlin 10 Jan, whose hours all have actuals."""
    hours = pd.date_range("2024-01-09T23:00Z", "2024-01-10T22:00Z", freq="h")  # due 9 Jan 11:00
    late = issue(
        hours, daily_curve(24) + 500.0, version="2", issued_at=pd.Timestamp("2024-01-10T12:00Z")
    )
    db.upsert_dataframe(engine, db.LoadForecastModel, late)
    return hours


def test_so_far_mae_uses_only_the_scored_hours_of_the_shown_issue(seeded: Engine) -> None:
    window = q.latest_forecast_frame(seeded).query("model_mw.notna()")
    scored = q.scored_hours(window)  # on time, and only the first hour has an actual yet
    assert list(scored["timestamp_utc"]) == [pd.Timestamp("2024-01-10T23:00Z")]

    hours = make_latest_issue_late(seeded)
    window = q.latest_forecast_frame(seeded).query("model_mw.notna()")
    assert list(window["timestamp_utc"]) == list(hours) and window["actual_mw"].notna().all()
    assert q.scored_hours(window).empty  # observed, but issued after the deadline


def forecast_caption(at) -> str:
    (caption,) = [c.value for c in at.caption if c.value.startswith("Issued")]
    return caption


def test_forecast_caption_shows_no_mae_when_no_hour_is_scored(
    seeded: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_latest_issue_late(seeded)
    caption = forecast_caption(run_app(seeded, monkeypatch))
    assert "24 of 24 hours issued after their deadline" in caption
    assert "24 already have actuals — no hour scored yet" in caption and "MAE" not in caption


def test_forecast_caption_does_not_mention_actuals_before_there_are_any(
    seeded: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    with seeded.begin() as conn:  # the only hour of the window that has an actual
        first_hour = pd.Timestamp("2024-01-10T23:00Z").to_pydatetime()
        conn.execute(delete(db.LoadActual).where(db.LoadActual.timestamp_utc == first_hour))
    assert forecast_caption(run_app(seeded, monkeypatch)) == (
        "Issued 2024-01-10 07:40 · on time (deadline 2024-01-10 12:00) · 24 hours"
    )


def test_the_page_says_when_the_model_estimated_late_load(
    seeded: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    note = "SMARD's load was late, so the model estimated the missing hours itself."
    at = run_app(seeded, monkeypatch)
    assert note not in [c.value for c in at.caption]
    normal = q.deadline_status(q.latest_forecast_frame(seeded).dropna(subset=["model_mw"]))

    with seeded.begin() as conn:  # the shown issue and the ones before it
        conn.execute(update(db.LoadForecastModel).values(horizon=D_PLUS_1_ESTIMATED))
    st.cache_data.clear()
    at = run_app(seeded, monkeypatch)
    assert [c.value for c in at.caption].count(note) == 1
    assert "on time (deadline 2024-01-10 12:00)" in forecast_caption(at)
    window = q.latest_forecast_frame(seeded).dropna(subset=["model_mw"])
    assert q.deadline_status(window) == normal and len(q.scored_hours(window)) == 1


def test_a_late_reissue_is_kept_but_never_scored(seeded: Engine) -> None:
    as_of = START + pd.Timedelta(days=DAYS, hours=-1)
    base = q.actual_vs_official(seeded, days=30, as_of=as_of)
    issues = q.model_issues(seeded, base)
    late = issues[~issues["on_time"]]
    assert list(late["timestamp_utc"]) == list(LATE_HOURS)  # stored, and known to be late
    aligned = q.aligned_frame(seeded, base, issues).set_index("timestamp_utc")
    assert (aligned.loc[LATE_HOURS, "model_mw"] != 99_999.0).all()  # v1's on-time issue scores
    status = q.forecast_status(seeded, base, issues)
    w7 = q.window_summary(aligned.reset_index(), days=7, as_of=as_of, status=status)
    assert (w7["on_time_pct"], w7["n_late"], w7["n_missing"]) == (100.0, 0, 0)
    assert w7["n_on_time"] == 24 * 7


def aligned_last(engine: Engine, *, days: int, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    return q.aligned_frame(engine, q.actual_vs_official(engine, days=days, as_of=as_of))


# --- Accuracy ---
def test_aligned_frame_scores_only_observed_hours_with_the_latest_issue(seeded: Engine) -> None:
    as_of = START + pd.Timedelta(days=DAYS)
    aligned = aligned_last(seeded, days=30, as_of=as_of)
    # v1 covered days 3-9 (7 days), v2 re-issued days 8-9; day 10 has no actuals yet.
    assert len(aligned) == 24 * 7
    by_version = aligned.groupby("model_version").size().to_dict()
    assert by_version == {"1": 24 * 5, "2": 24 * 2}
    assert aligned["actual_mw"].notna().all() and aligned["official_mw"].notna().all()

    only_two_days = aligned_last(seeded, days=2, as_of=as_of)
    assert set(only_two_days["model_version"]) == {"2"}


def test_window_summary_matches_the_training_metrics(seeded: Engine) -> None:
    as_of = START + pd.Timedelta(days=DAYS, hours=-1)  # "now" = the last observed hour
    aligned = aligned_last(seeded, days=30, as_of=as_of)
    w = q.window_summary(aligned, days=7, as_of=as_of)
    assert w["judged"] and w["n_hours"] == 24 * 7
    ref = compute_metrics(aligned["actual_mw"], aligned["model_mw"])
    assert w["model_mae"] == pytest.approx(ref["mae"]) and w["model_mape"] == pytest.approx(
        ref["mape"]
    )
    ref_off = compute_metrics(aligned["actual_mw"], aligned["official_mw"])
    assert w["official_mape"] == pytest.approx(ref_off["mape"])
    assert w["improvement_pct"] == pytest.approx(
        (ref_off["mae"] - ref["mae"]) / ref_off["mae"] * 100
    )
    assert w["model_beats_official"] is False  # v1's +3 GW bias dominates the week

    w2 = q.window_summary(aligned, days=2, as_of=as_of)  # only the accurate v2 days
    assert w2["judged"] and w2["model_beats_official"] is True


def test_window_summary_refuses_to_judge_on_too_few_hours() -> None:
    small = pd.DataFrame(
        {
            "timestamp_utc": pd.date_range(START, periods=5, freq="h", tz="UTC"),
            "actual_mw": [50_000.0] * 5,
            "model_mw": [50_100.0] * 5,
            "official_mw": [49_000.0] * 5,
            "model_version": "1",
        }
    )
    as_of = START + pd.Timedelta(hours=4)
    w = q.window_summary(small, days=7, as_of=as_of)
    assert w == {"days": 7, "n_hours": 5, "judged": False}
    assert q.window_summary(small.iloc[0:0], days=7, as_of=as_of) == {
        "days": 7,
        "n_hours": 0,
        "judged": False,
    }


def test_daily_accuracy(seeded: Engine) -> None:
    aligned = aligned_last(seeded, days=30, as_of=START + pd.Timedelta(days=DAYS))
    daily = q.daily_accuracy(aligned)
    assert len(daily) == 7 and (daily["n_hours"] == 24).all()
    assert daily["date"].is_monotonic_increasing
    # the last two days are v2 (accurate), the earlier five are v1 (biased by 3 GW)
    assert (daily["model_mae"].iloc[:5] > daily["official_mae"].iloc[:5]).all()
    assert (daily["model_mae"].iloc[5:] < daily["official_mae"].iloc[5:]).all()
    assert q.daily_accuracy(aligned.iloc[0:0]).empty


# --- Monitoring ---
def test_latest_check_parses_triggers_and_drift(seeded: Engine) -> None:
    events = q.monitoring_events(seeded)
    assert len(events) == 3 and events["created_at"].is_monotonic_decreasing
    check = q.latest_check(events)
    assert check is not None and check["triggered"] and check["model_version"] == "2"
    assert check["as_of"] == pd.Timestamp("2024-01-11T00:00Z")
    assert check["created_at"] == pd.Timestamp("2024-01-11T06:30Z")  # the retrain pass
    assert list(check["checks"]["name"]) == ["error", "official", "drift"]
    assert list(check["checks"]["fired"]) == [False, False, True]
    assert check["drift"]["share_drifted"] == 0.5
    # per-column table = monitored columns + the prediction column (target absent)
    assert list(check["drift_columns"]["column"]) == ["load_lag_24", "temp", "prediction"]
    assert list(check["drift_columns"]["drifted"]) == [True, False, False]


def test_latest_check_is_a_newer_triggered_retrain_not_a_stale_clear_check(
    engine: Engine,
) -> None:
    """A triggered pass is recorded only as ``retrain``; it must not hide behind day 1."""
    decision_day2 = {
        "checks": [
            {"name": "error", "fired": True, "value": 5.1, "threshold": 4.0, "detail": "MAPE"},
        ],
        "drift": None,
    }
    db.insert_monitoring_event(
        engine,
        created_at=datetime(2024, 1, 1, 6, tzinfo=UTC),
        as_of=datetime(2024, 1, 1, tzinfo=UTC),
        kind="check",
        triggered=False,
        model_version="1",
        details=json.dumps({"decision": {"checks": [], "drift": None}, "outcome": None}),
    )
    db.insert_monitoring_event(
        engine,
        created_at=datetime(2024, 1, 2, 6, tzinfo=UTC),
        as_of=datetime(2024, 1, 2, tzinfo=UTC),
        kind="retrain",
        triggered=True,
        decision="kept",
        reason="challenger not better",
        model_version="1",
        details=json.dumps({"decision": decision_day2, "outcome": {"decision": "kept"}}),
    )
    check = q.latest_check(q.monitoring_events(engine))
    assert check is not None
    assert check["as_of"] == pd.Timestamp("2024-01-02T00:00Z") and check["triggered"]
    assert list(check["checks"]["name"]) == ["error"]
    assert list(check["checks"]["fired"]) == [True]


def record_pass(engine: Engine, *, kind: str, triggered: bool, outcome: dict | None) -> None:
    """One monitoring pass as ``retrain.record_event`` stores it (champion v5 checked)."""
    db.insert_monitoring_event(
        engine,
        created_at=datetime(2024, 1, 2, 6, tzinfo=UTC),
        as_of=datetime(2024, 1, 2, tzinfo=UTC),
        kind=kind,
        triggered=triggered,
        decision=outcome["decision"] if outcome else None,
        model_version="5",
        details=json.dumps({"decision": {"checks": [], "drift": None}, "outcome": outcome}),
    )


def test_latest_pass_forced_retrain_that_promoted(engine: Engine) -> None:
    outcome = {
        "decision": "promoted",
        "champion_version": "5",
        "challenger_version": "6",
        "triggers": ["forced"],
    }
    record_pass(engine, kind=db.EVENT_RETRAIN, triggered=False, outcome=outcome)
    check = q.latest_check(q.monitoring_events(engine))
    assert check["forced"] and not check["triggered"] and check["outcome"] == "promoted"
    assert check["model_version"] == "5" and check["champion_version"] == "6"  # after the pass
    assert q.pass_headline(check) == "🟠 retrain forced · challenger promoted → v6"


def test_latest_pass_triggered_retrain_that_kept_the_champion(engine: Engine) -> None:
    outcome = {"decision": "kept", "champion_version": "5", "triggers": ["drift"]}
    record_pass(engine, kind=db.EVENT_RETRAIN, triggered=True, outcome=outcome)
    check = q.latest_check(q.monitoring_events(engine))
    assert check["triggered"] and not check["forced"] and check["outcome"] == "kept"
    assert check["champion_version"] == "5"
    assert q.pass_headline(check) == "🔴 retraining triggered · champion kept"


def test_latest_pass_kept_by_the_cv_gate(engine: Engine) -> None:
    outcome = {
        "decision": "kept",
        "champion_version": "5",
        "triggers": ["drift"],
        "cv_beats_all_baselines": False,
    }
    record_pass(engine, kind=db.EVENT_RETRAIN, triggered=True, outcome=outcome)
    check = q.latest_check(q.monitoring_events(engine))
    assert check["cv_gate"] == "failed" and check["champion_version"] == "5"
    assert q.pass_headline(check) == (
        "🔴 retraining triggered · champion kept (its CV did not beat every baseline)"
    )


def test_latest_pass_held_by_the_cooldown(engine: Engine) -> None:
    outcome = {
        "decision": "cooldown",
        "champion_version": "5",
        "triggers": ["7d MAPE"],
        "cooldown": "held",
    }
    record_pass(engine, kind=db.EVENT_RETRAIN, triggered=True, outcome=outcome)
    events = q.monitoring_events(engine)
    check = q.latest_check(events)
    assert check["outcome"] == "cooldown" and check["cooldown"] == "held"
    assert check["cv_gate"] is None
    assert q.pass_headline(check) == (
        "🔴 retraining triggered · cooldown after a rejected challenger: nothing trained"
    )
    assert list(q.event_timeline(events)["status"]) == ["cooldown"]


def test_latest_pass_dry_run_rejection_and_forced_bypass(engine: Engine) -> None:
    outcome = {
        "decision": "kept (dry-run)",
        "champion_version": "5",
        "triggers": ["forced"],
        "cooldown": "bypassed",
    }
    record_pass(engine, kind=db.EVENT_RETRAIN, triggered=False, outcome=outcome)
    check = q.latest_check(q.monitoring_events(engine))
    assert q.pass_headline(check) == (
        "🟠 retrain forced · dry run: champion would be kept · cooldown bypassed"
    )


def post_report(label: str, reason: str = "r") -> dict:
    return {"label": label, "reason": reason, "new_version": "6", "previous_version": "5"}


def record_pass_with_post(engine: Engine, post: dict | None, *, version: str = "6") -> None:
    db.insert_monitoring_event(
        engine,
        created_at=datetime(2024, 1, 2, 6, tzinfo=UTC),
        as_of=datetime(2024, 1, 2, tzinfo=UTC),
        kind=db.EVENT_CHECK,
        triggered=False,
        model_version=version,
        details=json.dumps(
            {"decision": {"checks": [], "drift": None}, "outcome": None, "post_promotion": post}
        ),
    )


def test_latest_pass_that_rolled_the_champion_back(engine: Engine) -> None:
    record_pass_with_post(engine, post_report("rolled_back"))
    db.insert_monitoring_event(  # the verdict's own event, recorded just before the pass
        engine,
        created_at=datetime(2024, 1, 2, 5, 59, tzinfo=UTC),
        as_of=datetime(2024, 1, 2, tzinfo=UTC),
        kind=db.EVENT_POST_PROMOTION,
        triggered=False,
        decision=db.DECISION_ROLLED_BACK,
        reason="v6 MAE 1,080 MW vs v5 1,000 MW",
        model_version="6",
    )
    events = q.monitoring_events(engine)
    check = q.latest_check(events)
    assert check["kind"] == db.EVENT_CHECK  # a verdict is not a pass
    assert check["model_version"] == "6" and check["champion_version"] == "5"  # after the pass
    assert q.pass_headline(check) == "🟢 all triggers clear · ⏪ v6 rolled back to v5"
    timeline = q.event_timeline(events)
    assert list(timeline["kind"]) == [db.EVENT_CHECK, db.EVENT_POST_PROMOTION]
    assert list(timeline["status"]) == ["ok", "rolled_back"]
    assert timeline.loc[1, "reason"] == "v6 MAE 1,080 MW vs v5 1,000 MW"
    # The hover names the role: a pass's champion, the version a verdict rolled back.
    assert list(timeline["version_label"]) == ["champion v6", "rolled-back v6"]


@pytest.mark.parametrize(
    ("label", "note"),
    [
        ("pending", " · post-promotion check of v6 pending (3 of 7 complete target days scored)"),
        ("confirmed", " · v6 confirmed against v5"),
        ("inconclusive", " · post-promotion check of v6 closed without a verdict"),
        ("rolled_back (report only)", " · post-promotion check of v6: rolled_back (report only)"),
        ("not_applicable", ""),
    ],
)
def test_latest_pass_post_promotion_notes(engine: Engine, label: str, note: str) -> None:
    record_pass_with_post(engine, post_report(label, "3 of 7 complete target days scored"))
    check = q.latest_check(q.monitoring_events(engine))
    assert check["champion_version"] == "6"  # nothing moved
    assert q.pass_headline(check) == "🟢 all triggers clear" + note


def test_latest_pass_recorded_before_the_check_existed(engine: Engine) -> None:
    record_pass(engine, kind=db.EVENT_CHECK, triggered=False, outcome=None)
    check = q.latest_check(q.monitoring_events(engine))
    assert check["post_promotion"] is None and q.post_promotion_note(check) == ""


def test_latest_pass_clear_check_is_unchanged(engine: Engine) -> None:
    record_pass(engine, kind=db.EVENT_CHECK, triggered=False, outcome=None)
    check = q.latest_check(q.monitoring_events(engine))
    assert not check["triggered"] and not check["forced"] and check["outcome"] is None
    assert check["champion_version"] == check["model_version"] == "5"
    assert q.pass_headline(check) == "🟢 all triggers clear"
    # a check whose triggers fired ran no retrain (e.g. --check-only)
    fired = {**check, "triggered": True}
    assert q.pass_headline(fired) == "🔴 triggers fired (check only, no retrain)"


def test_event_kinds_are_defined_once() -> None:
    """The writer (retrain) and the reader (dashboard) use the same kind strings."""
    from src.monitoring import retrain

    clear = SimpleNamespace(reasons=[])
    assert retrain._kind_and_reason(clear, None)[0] == db.EVENT_CHECK
    assert retrain._kind_and_reason(clear, SimpleNamespace(reason="r"))[0] == db.EVENT_RETRAIN


def test_event_timeline_status(seeded: Engine) -> None:
    timeline = q.event_timeline(q.monitoring_events(seeded))
    assert list(timeline["kind"]) == ["retrain", "check", "check"]
    assert list(timeline["status"]) == ["promoted", "triggered", "ok"]
    assert timeline.loc[2, "model_mape_7d"] == 2.5
    assert timeline.loc[2, "on_time_pct_7d"] == 98.2  # from the pass's details
    assert timeline.loc[:1, "on_time_pct_7d"].isna().all()  # passes recorded without it


def test_latest_check_survives_unparseable_details(engine: Engine) -> None:
    db.insert_monitoring_event(
        engine,
        as_of=datetime(2024, 1, 1, tzinfo=UTC),
        kind="check",
        triggered=False,
        details="{oops",
    )
    check = q.latest_check(q.monitoring_events(engine))
    assert check is not None and check["checks"].empty and check["drift"] is None


# --- Empty database + engine ---
def test_everything_handles_an_empty_database(engine: Engine) -> None:
    assert q.champion(engine) is None
    assert q.model_versions(engine).empty
    cov = q.coverage(engine)
    assert cov["first_actual"] is None and cov["n_hours"] == 0 and cov["completeness_pct"] is None
    assert q.latest_forecast_frame(engine).empty
    assert aligned_last(engine, days=30).empty
    assert q.actual_vs_official(engine, days=30).empty
    events = q.monitoring_events(engine)
    assert events.empty and q.latest_check(events) is None and q.event_timeline(events).empty


def test_make_engine_opens_postgres_read_only(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_create_engine(url, **kwargs):
        captured["url"], captured["kwargs"] = url, kwargs
        return object()

    monkeypatch.setattr(db, "create_engine", fake_create_engine)
    q.make_engine("postgresql://u:p@host/dbname?sslmode=require")
    assert captured["url"].startswith("postgresql+psycopg://")
    assert captured["kwargs"]["connect_args"] == {"options": "-c default_transaction_read_only=on"}
    assert captured["kwargs"]["pool_pre_ping"] is True

    q.make_engine("sqlite:///:memory:")
    assert "connect_args" not in captured["kwargs"]


def test_describe_database_never_leaks_credentials_or_the_host() -> None:
    text = q.describe_database("postgresql://alice:s3cret@ep-x.neon.tech/neondb?sslmode=require")
    assert text == "PostgreSQL · neondb"
    assert q.describe_database("sqlite:///data/x.db").startswith("SQLite")


# --- The page itself ---
def test_app_renders_every_panel(seeded: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    at = run_app(seeded, monkeypatch)
    assert not at.error

    labels = [m.label for m in at.metric]
    assert labels[:5] == [
        "Model error · last 30 days",
        "Official error · last 30 days",
        "Champion model",
        "Data coverage",
        "Collecting since",
    ]
    assert at.metric[2].value == "v2"
    assert at.metric[4].value == "2024-01-01"
    subheaders = [s.value for s in at.subheader]
    assert subheaders == [
        "Day-ahead forecast vs. actuals",
        "Accuracy over time: model vs. official forecast",
        "Monitoring status",
    ]
    assert any("on time (deadline" in c.value for c in at.caption)  # the latest issue
    assert any("load as SMARD showed it within 7 days" in c.value for c in at.caption)
    assert any("so far, on 1 scored hour(s): model MAE" in c.value for c in at.caption)


def seed_until_now(
    engine: Engine,
    model_error_mw: float,
    *,
    last_week_error_mw: float | None = None,
    official_error_mw: float = 2_000.0,
) -> int:
    """35 days of data ending now, because the page scores up to the real time.

    The official forecast is ``official_error_mw`` off, the model ``model_error_mw`` (in the last
    7 days ``last_week_error_mw``). On two days no forecast was on time - one has none, one only a
    late one - and there both are 20,000 MW off, so counting these hours would show. Returns the
    scored hours of the 30-day window.
    """
    now = pd.Timestamp.now(tz="UTC").floor("h")
    # One hour beyond now: the window stays full if the hour changes before the page is rendered.
    ts = pd.Series(
        pd.date_range(now - pd.Timedelta(days=35), now + pd.Timedelta(hours=1), freq="h")
    )
    day = ts.dt.tz_convert(LOCAL_TZ).dt.normalize()
    today = now.tz_convert(LOCAL_TZ).normalize()
    never, late = day == today - pd.DateOffset(days=12), day == today - pd.DateOffset(days=20)
    on_time = ~(never | late)

    load = pd.Series(daily_curve(len(ts)))
    error = pd.Series(model_error_mw, index=ts.index)
    if last_week_error_mw is not None:
        error[ts > now - pd.Timedelta(days=7)] = last_week_error_mw
    for table, column, values in (
        (db.LoadActual, "load_mw", load),
        (
            db.LoadForecastOfficial,
            "forecast_mw",
            load + np.where(on_time, official_error_mw, 20_000.0),
        ),
    ):
        rows = pd.DataFrame({"timestamp_utc": ts, column: values, "source": "smard"})
        db.store_with_history(engine, table, rows)
    in_time = issue(pd.DatetimeIndex(ts[on_time]), (load + error)[on_time].to_numpy(), version="3")
    too_late = issue(
        pd.DatetimeIndex(ts[late]),
        (load + 20_000.0)[late].to_numpy(),
        version="3",
        issued_at=ts[late].min(),
    )
    db.upsert_dataframe(engine, db.LoadForecastModel, pd.concat([in_time, too_late]))
    return 24 * 30 - int((never | late).sum())


@pytest.mark.parametrize(
    ("error_mw", "last_week_error_mw", "delta", "color", "last_week"),
    [
        (1_500.0, None, "-25.0 % vs official", "GREEN", "25.0 % lower"),
        (2_500.0, None, "+25.0 % vs official", "RED", "25.0 % higher"),
        (1_000.0, 3_000.0, "-", "GREEN", "50.0 % higher"),  # better, but not in the last week
    ],
)
def test_first_row_compares_both_forecasts_on_the_hours_forecast_on_time(
    engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
    error_mw: float,
    last_week_error_mw: float | None,
    delta: str,
    color: str,
    last_week: str,
) -> None:
    from streamlit.proto.Metric_pb2 import Metric

    n_hours = seed_until_now(engine, error_mw, last_week_error_mw=last_week_error_mw)
    at = run_app(engine, monkeypatch)
    model, official = at.metric[0], at.metric[1]
    if last_week_error_mw is None:
        assert model.value == f"{error_mw:,.0f} MW"
    assert official.value == "2,000 MW"  # the 20,000 MW hours without an on-time forecast are out
    assert model.delta.startswith(delta) and Metric.MetricColor.Name(model.color) == color
    small_text = at.main.caption[0].value
    assert small_text.startswith("MAPE ")
    assert f" · {n_hours} hours · on time {100 * n_hours / 720:.0f} % · " in small_text
    assert small_text.endswith(f"last 7 days: {last_week} than the official forecast")


def test_an_exact_official_forecast_shows_a_dash_instead_of_a_percentage(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """There is no percentage of zero. The division used to leave only an error on the page."""
    seed_until_now(engine, 1_500.0, official_error_mw=0.0)
    at = run_app(engine, monkeypatch)
    assert not at.error
    assert [m.value for m in at.metric[:2]] == ["1,500 MW", "0 MW"]
    assert at.metric[0].delta == "– vs official"  # noqa: RUF001
    assert at.main.caption[0].value.endswith("last 7 days: –")  # noqa: RUF001
    assert sum("official ahead by – on MAE" in m.value for m in at.markdown) == 2  # noqa: RUF001


def test_first_row_judges_nothing_below_a_day_of_scored_hours(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Right after the first forecast ever: too few scored hours, and no past forecast to draw."""
    now = pd.Timestamp.now(tz="UTC").floor("h")
    ts = pd.Series(pd.date_range(now - pd.Timedelta(days=3), now, freq="h"))
    for table, column, value in (
        (db.LoadActual, "load_mw", 50_000.0),
        (db.LoadForecastOfficial, "forecast_mw", 52_000.0),
    ):
        rows = pd.DataFrame({"timestamp_utc": ts, column: value, "source": "smard"})
        db.store_with_history(engine, table, rows)
    hours = pd.DatetimeIndex(ts[-14:-4])
    due = D_PLUS_1.issue_deadline(hours[0])
    first = issue(hours, 51_000.0, version="1", issued_at=due - V1_LEAD)
    db.upsert_dataframe(engine, db.LoadForecastModel, first)

    at = run_app(engine, monkeypatch)
    assert [m.value for m in at.metric[:2]] == ["–", "–"] and at.metric[0].delta == ""  # noqa: RUF001
    assert at.main.caption[0].value == "10 hour(s) scored so far · needs 24 to judge"
    assert q.latest_forecast_frame(engine)["past_model_mw"].isna().all()


def test_main_chart_draws_past_forecasts_thinner_and_without_a_version(
    seeded: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    traces = {trace["name"]: trace for trace in chart(run_app(seeded, monkeypatch), 0)["data"]}
    assert set(traces) == {
        "Official day-ahead forecast",
        "Past model forecasts",
        "Model forecast (v2)",
        "Actual load",
    }
    past, latest = traces["Past model forecasts"], traces["Model forecast (v2)"]
    assert past["line"]["color"] == latest["line"]["color"]
    assert past["line"]["width"] < latest["line"]["width"]
    drawn = [[y is not None for y in trace["y"]] for trace in (past, latest)]
    assert drawn == [[True] * 48 + [False] * 24, [False] * 48 + [True] * 24]


def test_daily_chart_does_not_force_a_label_on_every_day(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_until_now(engine, 1_500.0)
    axis = chart(run_app(engine, monkeypatch), 1)["layout"]["xaxis"]
    assert axis["title"]["text"] == "UTC day · last 90 days"
    assert "dtick" not in axis and "tickvals" not in axis  # Plotly picks dates that fit


def test_versions_table_names_the_task_of_each_version(
    seeded: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    export_version(seeded, "3", horizon=DAY_AHEAD.name, cv_mape=2.0)
    export_version(seeded, "4", horizon="weekly", cv_mape=5.0)  # a name the page does not know
    at = run_app(seeded, monkeypatch)
    table = next(d.value for d in at.dataframe if "CV MAPE" in d.value)
    assert list(table.columns[:4]) == ["version", "champion", "task", "CV MAPE"]
    assert dict(zip(table["version"], table["task"], strict=True)) == {
        "v4": "weekly",
        "v3": "next 24 hours",
        "v2": "tomorrow",
        "v1": "tomorrow",
    }
    assert "Compare the CV MAPE only between versions with the same task." in [
        c.value for c in at.caption
    ]


def test_app_renders_an_empty_database(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    at = run_app(engine, monkeypatch)
    assert [m.value for m in at.metric[:3]] == ["–", "–", "none yet"]  # noqa: RUF001
    assert any("No model forecast" in i.value for i in at.info)


DB_ERROR = "Could not read the database. Please try again in a few minutes."


@pytest.mark.parametrize(
    "url",
    [
        "sqlite:///{folder}/missing/x.db?mode=ro&uri=true",
        "postgresql://reader:hunter2@ep-secret-host.neon.tech:54x32/db",  # a broken port
        "ep-secret-host.neon.tech/db",  # not an address at all
    ],
    ids=["no-file", "bad-port", "no-url"],
)
def test_app_reports_a_wrong_database_address(monkeypatch, tmp_path, url: str) -> None:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DATABASE_URL", url.format(folder=tmp_path.as_posix()))
    at = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert [e.value for e in at.error] == [DB_ERROR]


@pytest.mark.parametrize(
    "query", ["coverage", "actual_vs_official", "latest_forecast_frame", "monitoring_events"]
)
def test_a_database_error_goes_to_the_log_and_not_on_the_page(
    seeded: Engine, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, query: str
) -> None:
    """The page is public, and a database error can name the server."""

    def unreachable(*args, **kwargs):
        cause = Exception("connection to server at ep-secret-host.neon.tech failed")
        raise OperationalError("SELECT 1", {}, cause)

    monkeypatch.setattr(q, query, unreachable)
    at = run_app(seeded, monkeypatch)
    assert [e.value for e in at.error] == [DB_ERROR]
    assert not at.metric and not at.subheader  # the message is all there is
    assert "ep-secret-host" in caplog.text


def test_the_page_opens_in_the_light_theme() -> None:
    """In the dark theme the line of the actual load is almost invisible."""
    config = PROJECT_ROOT / ".streamlit" / "config.toml"
    assert tomllib.loads(config.read_text(encoding="utf-8"))["theme"]["base"] == "light"


def test_dashboard_requirements_cover_its_imports() -> None:
    """Import the dashboard in a fresh interpreter: no training/serving library may be pulled in."""
    code = (
        "import sys, json; import dashboard.app; "
        "print(json.dumps(sorted({m.split('.')[0] for m in sys.modules})))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": "."},
    )
    loaded = set(json.loads(out.stdout.strip().splitlines()[-1]))
    heavy = [
        m
        for m in (
            "alembic",
            "lightgbm",
            "mlflow",
            "evidently",
            "sklearn",
            "torch",
            "fastapi",
            "optuna",
        )
        if m in loaded
    ]
    assert not heavy, f"dashboard imports heavy modules: {heavy}"

    listed = {
        Requirement(line).name
        for line in (PROJECT_ROOT / "dashboard" / "requirements.txt").read_text().splitlines()
        if line.strip() and not line.startswith(("#", "-"))  # "-": the -c line
    }
    assert {"streamlit", "plotly", "pandas", "sqlalchemy", "psycopg", "pydantic-settings"} <= listed
    assert not ({"lightgbm", "mlflow", "evidently", "torch", "fastapi"} & listed)
