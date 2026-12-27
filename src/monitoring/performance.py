"""Performance monitoring: model vs actuals vs the official day-ahead forecast.

``compute_report`` scores the model's stored day-ahead forecast and the official
forecast against the actuals on exactly the same hours (inner join of the three
tables) over rolling 7-day and 30-day windows ending at ``as_of``, plus a per-day
series for the dashboard. Only forecasts issued by their deadline are scored; each
window also counts the hours whose forecast was on time, late or missing. The metric
code is shared with the dashboard in ``src.monitoring.metrics``.

``backtest_vs_official`` covers the time before live history exists: it trains a
LightGBM on all data strictly before the last ``days`` days, predicts that window with
day-ahead features and scores it against the official forecast on the same hours. It
never uses the champion itself, which has seen those hours. Its load, as input and as the
truth, is the early value the live scores use (``src.monitoring.metrics``), so SMARD's late
corrections do not change its result. It also trains on early values, the live model on the
newest ones; that makes no measurable difference (docs/engineering-log.md §15). Its holdout
weather is what ``weather_hourly`` holds - mostly measured (reanalysis); ``--fair-weather``
replays each D+1 issue with the weather forecast available at the time instead
(``src.monitoring.fair_backtest``).

CLI::

    python -m src.monitoring.performance [--as-of ...] [--backtest-days 30 [--fair-weather]]
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd
from sqlalchemy.engine import Engine

from config.log import configure_logging
from src.data import db
from src.data.db import SOURCE_SMARD
from src.features.build_features import TARGET, build_features
from src.features.horizons import D_PLUS_1, DAY_AHEAD, HORIZONS, Horizon
from src.monitoring.metrics import (
    MIN_WINDOW_HOURS,
    WINDOWS_DAYS,
    HeadToHead,
    WindowMetrics,
    actual_vs_official,
    daily_metrics,
    forecast_status,
    model_issues,
    official_accuracy,
    score_pair,
    window_metrics,
    with_model_forecast,
)

log = logging.getLogger(__name__)


@dataclass
class PerformanceReport:
    as_of: pd.Timestamp
    windows: list[WindowMetrics]
    daily: pd.DataFrame
    n_aligned_hours: int
    model_versions: list[str] = field(default_factory=list)
    official_only: dict[int, dict[str, Any]] = field(default_factory=dict)

    def window(self, days: int) -> WindowMetrics | None:
        return next((w for w in self.windows if w.window_days == days), None)

    @property
    def has_data(self) -> bool:
        return any(w.judged for w in self.windows)

    def to_dict(self) -> dict[str, Any]:
        return {
            "as_of": self.as_of.isoformat(),
            "n_aligned_hours": self.n_aligned_hours,
            "model_versions": self.model_versions,
            "windows": [
                {**asdict(w), "start": w.start.isoformat(), "end": w.end.isoformat()}
                for w in self.windows
            ],
            "official_only": self.official_only,
        }

    def summary(self) -> str:
        lines = [
            f"Performance as of {self.as_of:%Y-%m-%d %H:%M}Z "
            f"(official benchmark: SMARD, "
            f"model versions scored: {self.model_versions or '-'})"
        ]
        if not self.has_data:
            lines.append(
                f"  no scorable model forecasts yet ({self.n_aligned_hours} aligned hours) - "
                "the live head-to-head starts once forecast hours receive actuals."
            )
        for w in self.windows:
            if not w.judged:
                lines.append(
                    f"  {w.window_days:>2}d: {w.n_hours} aligned hours (< {MIN_WINDOW_HOURS}) - not judged"
                    + punctuality(w)
                )
                continue
            verdict = "BEATS" if w.model_beats_official else "LOSES TO"
            lines.append(
                f"  {w.window_days:>2}d ({w.n_hours}h): model MAE {w.model_mae:,.0f} MW / "
                f"{w.model_mape:.2f}%  vs official {w.official_mae:,.0f} MW / "
                f"{w.official_mape:.2f}%  -> model {verdict} official ({w.improvement_pct:+.1f}%)"
                + punctuality(w)
            )
        for days, m in self.official_only.items():
            lines.append(
                f"  official forecast alone, last {days}d ({m['n_hours']}h): "
                f"MAE {m['mae']:,.0f} MW / {m['mape']:.2f}%"
            )
        return "\n".join(lines)


def punctuality(w: WindowMetrics) -> str:
    if w.on_time_pct is None:
        return ""
    return f"; on time {w.on_time_pct:.0f}% ({w.n_late} late, {w.n_missing} missing)"


def compute_report(
    engine: Engine,
    *,
    as_of: pd.Timestamp | None = None,
    windows: tuple[int, ...] = WINDOWS_DAYS,
    model_version: str | None = None,
) -> PerformanceReport:
    """Head-to-head per window; the on-time counts always cover every model version."""
    as_of = db.to_utc(as_of) if as_of is not None else pd.Timestamp.now(tz="UTC").floor("h")
    start = as_of - pd.Timedelta(days=max(windows))
    base = actual_vs_official(engine, start=start, end=as_of)
    base = base[base["timestamp_utc"] > start].reset_index(drop=True)
    issues = model_issues(engine, base)
    aligned = with_model_forecast(engine, base, model_version=model_version, issues=issues)
    status = forecast_status(engine, base, issues)
    report = PerformanceReport(
        as_of=as_of,
        windows=[window_metrics(aligned, as_of, d, status) for d in windows],
        daily=daily_metrics(aligned),
        n_aligned_hours=len(aligned),
        model_versions=[] if aligned.empty else sorted(aligned["model_version"].unique()),
    )
    for d in windows:
        oa = official_accuracy(base, as_of, d)
        if oa["mae"] is not None:
            report.official_only[d] = oa
    log.info("performance report:\n%s", report.summary())
    return report


# --- Out-of-sample backtest vs the official forecast ---
@dataclass(kw_only=True)
class BacktestReport(HeadToHead):
    start: pd.Timestamp
    end: pd.Timestamp
    n_hours: int
    train_rows: int
    train_end: pd.Timestamp
    daily: pd.DataFrame
    by_hour: pd.DataFrame  # hour-of-day (local) breakdown

    def summary(self) -> str:
        verdict = "BEATS" if self.model_beats_official else "LOSES TO"
        days_won = int((self.daily["model_mae"] < self.daily["official_mae"]).sum())
        return (
            f"Out-of-sample backtest {self.start:%Y-%m-%d} -> {self.end:%Y-%m-%d} "
            f"({self.n_hours}h; model trained on {self.train_rows:,} rows up to {self.train_end:%Y-%m-%d}):\n"
            f"  model    MAE {self.model_mae:,.0f} MW / MAPE {self.model_mape:.2f}%\n"
            f"  official MAE {self.official_mae:,.0f} MW / MAPE {self.official_mape:.2f}%\n"
            f"  -> model {verdict} the official forecast ({self.improvement_pct:+.1f}% MAE); "
            f"model wins {days_won}/{len(self.daily)} days"
        )


def split_for_backtest(
    frame: pd.DataFrame, days: int, as_of: pd.Timestamp | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(train, holdout)``: every row up to ``as_of - days``, then the ``days`` after it.

    ``as_of`` defaults to the frame's last hour. Raises when there is less than a year to
    train on or nothing to score.
    """
    from src.models.evaluate import DEFAULT_MIN_TRAIN_HOURS

    as_of = db.to_utc(as_of) if as_of is not None else frame.index.max()
    holdout_start = as_of - pd.Timedelta(days=days)
    train = frame[frame.index <= holdout_start]
    holdout = frame[(frame.index > holdout_start) & (frame.index <= as_of)]
    if len(train) < DEFAULT_MIN_TRAIN_HOURS or holdout.empty:
        raise ValueError("not enough data for a backtest (need >= 1 year of training rows)")
    return train, holdout


def read_official(engine: Engine, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """The official (SMARD) day-ahead forecast for ``[start, end]``, indexed by hour."""
    return db.read_table(
        engine, db.LoadForecastOfficial, start=start, end=end, source=SOURCE_SMARD
    ).set_index("timestamp_utc")["forecast_mw"]


def backtest_vs_official(
    engine: Engine,
    *,
    days: int = 30,
    as_of: pd.Timestamp | None = None,
    params: dict[str, Any] | None = None,
    frame: pd.DataFrame | None = None,
    horizon: Horizon = DAY_AHEAD,
) -> BacktestReport:
    """Train once before the window, forecast it with ``horizon``-valid features, compare."""
    from src.models.train import fit_model

    if frame is None:
        frame = build_features(engine, output=None, early_load=True)
    train, holdout = split_for_backtest(frame, days, as_of)

    model, cols = fit_model(train, horizon, params)
    pred = pd.Series(model.predict(holdout[cols]), index=holdout.index, name="model_mw")

    official = read_official(engine, holdout.index.min(), holdout.index.max())
    aligned = pd.DataFrame({"actual_mw": holdout[TARGET], "model_mw": pred}).join(
        official.rename("official_mw"), how="inner"
    )
    if len(aligned) < MIN_WINDOW_HOURS:
        raise ValueError(f"only {len(aligned)} hours have an official forecast in the window")
    aligned = aligned.rename_axis("timestamp_utc").reset_index()
    s = score_pair(aligned)

    local_hour = aligned["timestamp_utc"].dt.tz_convert("Europe/Berlin").dt.hour
    by_hour = (
        aligned.assign(
            hour=local_hour,
            model_ae=(aligned["model_mw"] - aligned["actual_mw"]).abs(),
            official_ae=(aligned["official_mw"] - aligned["actual_mw"]).abs(),
        )
        .groupby("hour")[["model_ae", "official_ae"]]
        .mean()
        .rename(columns={"model_ae": "model_mae", "official_ae": "official_mae"})
        .reset_index()
    )
    report = BacktestReport(
        start=aligned["timestamp_utc"].min(),
        end=aligned["timestamp_utc"].max(),
        n_hours=len(aligned),
        train_rows=len(train),
        train_end=train.index.max(),
        daily=daily_metrics(aligned),
        by_hour=by_hour,
        **s,
    )
    log.info("backtest:\n%s", report.summary())
    return report


# --- CLI ---
def main(argv: list[str] | None = None) -> int:
    configure_logging()
    p = argparse.ArgumentParser(prog="python -m src.monitoring.performance")
    p.add_argument("--as-of", default=None)
    p.add_argument("--model-version", default=None)
    p.add_argument("--backtest-days", type=int, default=0, help="also run an OOS backtest")
    p.add_argument(
        "--fair-weather",
        action="store_true",
        help="backtest with the weather forecast available at each D+1 issue (Open-Meteo "
        "Previous Runs), next to measured weather on the same hours (src.monitoring.fair_backtest)",
    )
    # The production champion's horizon, like src.models.train.
    p.add_argument("--horizon", choices=sorted(HORIZONS), default=D_PLUS_1.name)
    p.add_argument("--database-url", default=None)
    args = p.parse_args(argv)
    horizon = HORIZONS[args.horizon]
    if args.fair_weather and not args.backtest_days:
        p.error("--fair-weather needs --backtest-days")
    if args.fair_weather and not horizon.calendar_day:
        p.error(f"--fair-weather replays the D+1 issue; horizon {horizon.name} has none")

    engine = db.get_engine(args.database_url)
    report = compute_report(
        engine,
        as_of=pd.Timestamp(args.as_of) if args.as_of else None,
        model_version=args.model_version,
    )
    print(report.summary())
    if args.fair_weather:
        from src.monitoring.fair_backtest import fair_backtest_vs_official

        print()
        fair = fair_backtest_vs_official(
            engine,
            days=args.backtest_days,
            as_of=pd.Timestamp(args.as_of) if args.as_of else None,
            horizon=horizon,
            progress=lambda line: print(line, flush=True),
        )
        print()
        print(fair.summary())
        print("\nPer month (MAE, MW; Berlin target months):")
        print(fair.monthly().to_string(index=False, float_format=lambda v: f"{v:,.0f}"))
    elif args.backtest_days:
        bt = backtest_vs_official(
            engine,
            days=args.backtest_days,
            as_of=pd.Timestamp(args.as_of) if args.as_of else None,
            horizon=horizon,
        )
        print()
        print(bt.summary())
        print("\nPer day (MAE, MW):")
        print(bt.daily.to_string(index=False, float_format=lambda v: f"{v:,.0f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
