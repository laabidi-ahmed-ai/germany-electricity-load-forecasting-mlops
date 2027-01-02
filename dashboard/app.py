"""Live dashboard: Germany day-ahead load forecast vs. actuals vs. the official forecast.

Reads straight from the project database (``DATABASE_URL``: Streamlit secret, environment
variable or ``.env``) through the read-only queries in ``dashboard.queries``. Nothing is
computed ahead of time: the batch jobs write forecasts and monitoring events, this page
just scores and draws them.

Run locally with ``make dashboard`` (``streamlit run dashboard/app.py``).
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy.engine import Engine

# `streamlit run dashboard/app.py` puts only dashboard/ on the path.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings  # noqa: E402
from dashboard import queries as q  # noqa: E402
from src.data.db import EVENT_CHECK, EVENT_POST_PROMOTION, EVENT_RETRAIN  # noqa: E402
from src.features.horizons import D_PLUS_1, D_PLUS_1_ESTIMATED, DAY_AHEAD  # noqa: E402

log = logging.getLogger(__name__)

CACHE_TTL_SECONDS = 10 * 60
DB_ERROR = "Could not read the database. Please try again in a few minutes."
COLORS = {
    "actual": "#1f2937",
    "model": "#2563eb",
    "official": "#9ca3af",
    "ok": "#16a34a",
    "bad": "#dc2626",
}
PLOT_TEMPLATE = "plotly_white"
# What each horizon forecasts, in words; any other horizon is shown by its stored name.
TASKS = {DAY_AHEAD.name: "next 24 hours", D_PLUS_1.name: "tomorrow"}
NA = "–"  # noqa: RUF001 - en dash shown for missing values


# --- Data access (cached per database URL) ---
def resolve_database_url() -> str:
    """Streamlit secret first (Community Cloud), then the environment / ``.env`` / default."""
    try:
        secret = st.secrets.get("DATABASE_URL")
    except Exception:  # no secrets.toml at all - normal outside Community Cloud
        secret = None
    return str(secret) if secret else get_settings().database_url


@st.cache_resource(show_spinner=False)
def engine_for(url: str) -> Engine:
    return q.make_engine(url)


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def load_headline(url: str) -> dict[str, Any]:
    eng = engine_for(url)
    return {"champion": q.champion(eng), "coverage": q.coverage(eng)}


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def load_latest_forecast(url: str) -> pd.DataFrame:
    return q.latest_forecast_frame(engine_for(url))


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def load_accuracy(url: str, days: int) -> dict[str, Any]:
    eng = engine_for(url)
    as_of = pd.Timestamp.now(tz="UTC").floor("h")
    base = q.actual_vs_official(eng, days=days, as_of=as_of)  # days >= 30 (slider minimum)
    issues = q.model_issues(eng, base)
    aligned = q.aligned_frame(eng, base, issues)
    status = q.forecast_status(eng, base, issues)
    return {
        "aligned": aligned,
        "daily": q.daily_accuracy(aligned),
        "windows": [
            q.window_summary(aligned, days=d, as_of=as_of, status=status) for d in q.WINDOWS_DAYS
        ],
    }


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def load_monitoring(url: str) -> dict[str, Any]:
    eng = engine_for(url)
    events = q.monitoring_events(eng)
    return {
        "latest_check": q.latest_check(events),
        "timeline": q.event_timeline(events),
        "versions": q.model_versions(eng),
    }


# --- Formatting helpers ---
def fmt_ts(ts: pd.Timestamp | None, tz: str, fmt: str = "%Y-%m-%d %H:%M") -> str:
    if ts is None or pd.isna(ts):
        return NA
    return pd.Timestamp(ts).tz_convert(tz).strftime(fmt)


def fmt_pct(value: float | None, digits: int = 2) -> str:
    return NA if value is None or pd.isna(value) else f"{value:.{digits}f} %"


def fmt_mw(value: float | None) -> str:
    return NA if value is None or pd.isna(value) else f"{value:,.0f} MW"


def age_text(ts: pd.Timestamp | None) -> str:
    if ts is None or pd.isna(ts):
        return "no data"
    hours = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(ts)) / pd.Timedelta(hours=1)
    if hours < 1.5:
        return "up to date"
    return f"{hours:.0f} h ago" if hours < 48 else f"{hours / 24:.0f} days ago"


def to_tz(series: pd.Series, tz: str) -> pd.Series:
    return series.dt.tz_convert(tz)


def on_time_text(window: dict[str, Any]) -> str:
    """`` · on time 98 %`` for a window summary with on-time counts, else nothing."""
    pct = window.get("on_time_pct")
    return "" if pct is None else f" · on time {pct:.0f} %"


def unjudged_text(window: dict[str, Any]) -> str:
    """Why a window has no score yet: too few scored hours."""
    return f"{window['n_hours']} hour(s) scored so far · needs {q.MIN_WINDOW_HOURS} to judge"


def comparison_text(window: dict[str, Any]) -> str:
    """The model's average error against the official one, in words, better or worse."""
    if not window["judged"]:
        return unjudged_text(window)
    if window["improvement_pct"] is None:  # the official forecast was right on every hour
        return NA
    side = "lower" if window["model_beats_official"] else "higher"
    return f"{abs(window['improvement_pct']):.1f} % {side} than the official forecast"


# --- Panels ---
def panel_headline(head: dict[str, Any], acc: dict[str, Any], tz: str) -> None:
    champ, cov = head["champion"], head["coverage"]
    windows = {w["days"]: w for w in acc["windows"]}
    w7, w30 = windows[7], windows[30]

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        if w30["judged"]:
            gain = w30["improvement_pct"]
            delta = NA if gain is None else f"{-gain:+.1f} %"  # minus: a lower error
            st.metric(
                "Model error · last 30 days",
                fmt_mw(w30["model_mae"]),
                delta=f"{delta} vs official",
                delta_color="inverse",
            )
            st.caption(
                f"MAPE {fmt_pct(w30['model_mape'])} · {w30['n_hours']} hours{on_time_text(w30)} · "
                f"last 7 days: {comparison_text(w7)}"
            )
        else:
            st.metric("Model error · last 30 days", NA)
            st.caption(unjudged_text(w30) + on_time_text(w30))
    with c2:
        st.metric("Official error · last 30 days", fmt_mw(w30.get("official_mae")))
        st.caption(
            f"MAPE {fmt_pct(w30.get('official_mape'))} · the benchmark to beat, "
            "on the same hours as the model"
        )
    with c3:
        if champ is None:
            st.metric("Champion model", "none yet")
            st.caption("No exported model - run the bootstrap workflow.")
        else:
            st.metric("Champion model", f"v{champ['version']}")
            cv = champ["metrics"].get("lightgbm_mape_mean")
            st.caption(
                f"promoted {fmt_ts(champ['promoted_at'], tz, '%Y-%m-%d')} · "
                f"CV MAPE {fmt_pct(cv)} · {champ['n_versions']} version(s)"
            )
    with c4:
        pct = cov["completeness_pct"]
        st.metric("Data coverage", NA if pct is None else f"{pct:.1f} %")
        st.caption(
            f"{cov['n_hours']:,} hourly actuals · latest {fmt_ts(cov['last_actual'], tz)} ({age_text(cov['last_actual'])})"
        )
    with c5:
        first = cov["first_actual"]
        st.metric("Collecting since", fmt_ts(first, tz, "%Y-%m-%d"))
        if first is not None:
            days = (pd.Timestamp.now(tz="UTC") - first).days
            st.caption(
                f"{days:,} days of hourly load · last model forecast {fmt_ts(cov['last_model_forecast'], tz)}"
            )


def panel_forecast(frame: pd.DataFrame, tz: str) -> None:
    st.subheader("Day-ahead forecast vs. actuals")
    if frame.empty:
        st.info("No model forecast in the database yet - the daily forecast job has not run.")
        return
    window = frame[frame["model_mw"].notna()]
    observed = window[window["actual_mw"].notna()]
    scored = q.scored_hours(window)  # on time and observed: what the accuracy panel counts
    issued = window["issued_at"].iloc[0]
    version = window["model_version"].iloc[0]
    x = to_tz(frame["timestamp_utc"], tz)

    fig = go.Figure()
    fig.add_vrect(
        x0=to_tz(window["timestamp_utc"], tz).min(),
        x1=to_tz(window["timestamp_utc"], tz).max(),
        fillcolor="#eff6ff",
        opacity=0.6,
        line_width=0,
        layer="below",
        annotation_text="forecast window",
        annotation_position="top left",
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=frame["official_mw"],
            name="Official day-ahead forecast",
            line={"color": COLORS["official"], "dash": "dot", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=frame["past_model_mw"],
            name="Past model forecasts",  # no version: older ones may have issued them
            line={"color": COLORS["model"], "width": 1.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=frame["model_mw"],
            name=f"Model forecast (v{version})",
            line={"color": COLORS["model"], "width": 3},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=frame["actual_mw"],
            name="Actual load",
            line={"color": COLORS["actual"], "width": 2},
        )
    )
    fig.update_layout(
        template=PLOT_TEMPLATE,
        height=420,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        yaxis_title="MW",
        xaxis_title=f"time ({tz})",
        hovermode="x unified",
        # on a phone the legend takes several rows: let it grow upwards, not over the lines
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
    )
    st.plotly_chart(fig, width="stretch")

    due = q.deadline_status(window)
    if due["n_on_time"] == due["n_hours"]:
        timing = f"on time (deadline {fmt_ts(due['deadline'], tz)})"
    else:
        late = due["n_hours"] - due["n_on_time"]
        timing = f"{late} of {due['n_hours']} hours issued after their deadline: kept, not scored"
    text = f"Issued {fmt_ts(issued, tz)} · {timing} · {len(window)} hours"
    if not observed.empty:  # usually the window is tomorrow: nothing to say about actuals yet
        text += f" · {len(observed)} already have actuals — "
        if scored.empty:
            text += "no hour scored yet"
        else:
            model_mae = q.compute_metrics(scored["actual_mw"], scored["model_mw"])["mae"]
            official_mae = q.compute_metrics(scored["actual_mw"], scored["official_mw"])["mae"]
            text += (
                f"so far, on {len(scored)} scored hour(s): model MAE {fmt_mw(model_mae)} · "
                f"official MAE {fmt_mw(official_mae)}"
            )
    st.caption(text)
    if window["horizon"].iloc[0] == D_PLUS_1_ESTIMATED:
        st.caption("SMARD's load was late, so the model estimated the missing hours itself.")


def panel_accuracy(acc: dict[str, Any], head: dict[str, Any], days: int, tz: str) -> None:
    st.subheader("Accuracy over time: model vs. official forecast")
    st.caption(
        "Each hour is scored with the latest forecast issued by its deadline, whichever model "
        "version issued it; late issues are stored but not scored. Both forecasts are compared "
        "with the load as SMARD showed it within 7 days after the hour, so its corrections of "
        "whole months about ten weeks later do not change past scores."
    )
    daily, windows = acc["daily"], acc["windows"]

    cols = st.columns(2)
    for col, w in zip(cols, windows, strict=True):
        with col:
            if not w["judged"]:
                st.markdown(
                    f"**Last {w['days']} days** — {w['n_hours']} hour(s) scored, need {q.MIN_WINDOW_HOURS}"
                    + on_time_text(w)
                )
                continue
            verdict = "model ahead" if w["model_beats_official"] else "official ahead"
            gain = w["improvement_pct"]
            lead = NA if gain is None else f"{abs(gain):.1f} %"
            st.markdown(
                f"**Last {w['days']} days** — {w['n_hours']} hours · {verdict} by {lead} on MAE"
                + on_time_text(w)
            )
            table = pd.DataFrame(
                {
                    "Model": [fmt_pct(w["model_mape"]), fmt_mw(w["model_mae"])],
                    "Official": [fmt_pct(w["official_mape"]), fmt_mw(w["official_mae"])],
                },
                index=["MAPE", "MAE"],
            )
            st.table(table)

    if daily.empty:
        st.info(
            "The live head-to-head starts once forecast hours receive their actuals "
            "(the first full day after the forecast job's first run)."
        )
    else:
        x = daily["date"].dt.tz_localize(None)  # UTC days, drawn as plain dates
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=x,
                y=daily["official_mape"],
                name="Official forecast",
                mode="lines+markers",
                line={"color": COLORS["official"], "width": 2},
                customdata=daily["n_hours"],
                hovertemplate="%{y:.2f} %",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=daily["model_mape"],
                name="Model",
                mode="lines+markers",
                line={"color": COLORS["model"], "width": 3},
                customdata=daily["n_hours"],
                hovertemplate="%{y:.2f} % (%{customdata} h)",
            )
        )
        fig.update_layout(
            template=PLOT_TEMPLATE,
            height=360,
            margin={"l": 10, "r": 10, "t": 30, "b": 10},
            yaxis_title="daily MAPE (%)",
            xaxis={
                "title": f"UTC day · last {days} days",
                "tickformat": "%b %d",
            },
            hovermode="x unified",
            legend={"orientation": "h", "y": 1.1, "x": 0},
        )
        st.plotly_chart(fig, width="stretch")

    champ = head["champion"]
    if champ is not None and champ["metrics"]:
        m = champ["metrics"]
        st.caption(
            f"Offline reference (expanding-window CV on {fmt_ts(champ['train_start'], tz, '%Y-%m')} → "
            f"{fmt_ts(champ['train_end'], tz, '%Y-%m')}): LightGBM MAE {fmt_mw(m.get('lightgbm_mae_mean'))}, "
            f"MAPE {fmt_pct(m.get('lightgbm_mape_mean'))} · seasonal-naive MAE "
            f"{fmt_mw(m.get('seasonal_naive_168_mae_mean'))} (weekly) / "
            f"{fmt_mw(m.get('seasonal_naive_24_mae_mean', m.get('seasonal_naive_48_mae_mean')))} (daily)."
        )


def panel_monitoring(mon: dict[str, Any], tz: str) -> None:
    st.subheader("Monitoring status")
    check, timeline, versions = mon["latest_check"], mon["timeline"], mon["versions"]

    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Latest monitoring pass**")
        if check is None:
            st.info("No monitoring events yet - the daily monitor job has not run.")
        else:
            st.markdown(
                f"{q.pass_headline(check)} · as of {fmt_ts(check['as_of'], tz)} · "
                f"champion at this pass v{check['champion_version']}"
            )
            st.caption(
                "The error and official triggers score only the champion's own forecasts, up to "
                "the time of this pass; the figures above include every version, up to now, so "
                "they can differ. Above its threshold, the error trigger fires only if the "
                "official forecast did no better on the same hours, or the error is over twice "
                "the threshold; the detail column says which case applied."
            )
            checks = check["checks"]
            if not checks.empty:
                shown = pd.DataFrame(
                    {
                        "trigger": checks["name"],
                        "status": checks["fired"].map({True: "🔴 fired", False: "🟢 ok"}),
                        "value": checks["value"].map(
                            lambda v: NA if v is None or pd.isna(v) else f"{v:.2f}"
                        ),
                        "threshold": checks["threshold"],
                        "detail": checks["detail"],
                    }
                )
                st.dataframe(shown, hide_index=True, width="stretch")
            drift, drift_cols = check["drift"], check["drift_columns"]
            if check["drift_error"]:
                st.warning(f"Drift check failed: {check['drift_error']}")
            elif drift is not None and not drift_cols.empty:
                st.markdown(
                    f"Drift: **{drift['n_drifted']}/{drift['n_monitored']}** features drifted "
                    f"(share {drift['share_drifted']:.0%}, threshold {drift['drift_share_threshold']:.0%}) · "
                    f"prediction drift **{'yes' if drift['prediction_drift'] else 'no'}** · "
                    f"target drift **{'yes' if drift['target_drift'] else 'no'}**"
                )
                fig = go.Figure()
                fig.add_trace(
                    go.Bar(
                        x=drift_cols["score"],
                        y=drift_cols["column"],
                        orientation="h",
                        name="drift score",
                        marker_color=[
                            COLORS["bad"] if d else COLORS["ok"] for d in drift_cols["drifted"]
                        ],
                        hovertemplate="%{y}: %{x:.3f}<extra></extra>",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=drift_cols["threshold"],
                        y=drift_cols["column"],
                        mode="markers",
                        name="threshold",
                        marker={
                            "symbol": "line-ns",
                            "size": 18,
                            "color": COLORS["actual"],
                            "line": {"width": 2},
                        },
                    )
                )
                fig.update_layout(
                    template=PLOT_TEMPLATE,
                    height=max(220, 28 * len(drift_cols) + 80),
                    margin={"l": 10, "r": 10, "t": 10, "b": 10},
                    xaxis_title="normed Wasserstein distance",
                    yaxis={"autorange": "reversed"},
                    showlegend=False,
                )
                st.plotly_chart(fig, width="stretch")
                st.caption(
                    "Current window vs. the same season of the training data; the bar is the shift in units of the reference standard deviation, the tick its threshold."
                )

    with right:
        st.markdown("**Model versions**")
        if versions.empty:
            st.info("No exported model versions.")
        else:
            shown = pd.DataFrame(
                {
                    "version": versions["version"].map(lambda v: f"v{v}"),
                    "champion": versions["is_champion"].map({True: "⭐", False: ""}),
                    "task": versions["horizon"].map(lambda h: TASKS.get(h, h)),
                    "CV MAPE": versions["cv_mape"].map(fmt_pct),
                    "trained on": versions.apply(
                        lambda r: (
                            f"{fmt_ts(r['train_start'], tz, '%Y-%m-%d')} → {fmt_ts(r['train_end'], tz, '%Y-%m-%d')}"
                        ),
                        axis=1,
                    ),
                    "exported": versions["created_at"].map(lambda t: fmt_ts(t, tz)),
                    "promoted": versions["promoted_at"].map(lambda t: fmt_ts(t, tz)),
                }
            )
            st.dataframe(shown, hide_index=True, width="stretch")
            st.caption("Compare the CV MAPE only between versions with the same task.")

    st.markdown("**Retraining timeline**")
    if timeline.empty:
        st.caption("No events yet.")
        return
    palette = {
        "ok": COLORS["ok"],
        "triggered": COLORS["bad"],
        "promoted": COLORS["model"],
        "kept": "#f59e0b",
        "skipped": COLORS["official"],
        "cooldown": "#6b7280",
        "promoted (dry-run)": "#93c5fd",
        "kept (dry-run)": "#fcd34d",
        "confirmed": COLORS["ok"],
        "rolled_back": COLORS["bad"],
        "inconclusive": "#6b7280",
    }
    symbols = {"promoted": "diamond", "confirmed": "diamond", "rolled_back": "x"}
    fig = go.Figure()
    for status, g in timeline.groupby("status", sort=False):
        fig.add_trace(
            go.Scatter(
                x=to_tz(g["created_at"], tz),
                y=g["kind"],
                mode="markers",
                name=status,
                marker={
                    "size": 13,
                    "color": palette.get(status, COLORS["actual"]),
                    "symbol": symbols.get(status, "circle"),
                },
                customdata=g[["version_label", "reason"]].fillna("").to_numpy(),
                hovertemplate="%{x}<br>%{customdata[0]}<br>%{customdata[1]}<extra>"
                + status
                + "</extra>",
            )
        )
    fig.update_layout(
        template=PLOT_TEMPLATE,
        height=220,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        xaxis_title=f"time ({tz})",
        yaxis={
            "categoryorder": "array",
            "categoryarray": [EVENT_POST_PROMOTION, EVENT_RETRAIN, EVENT_CHECK],
        },
        legend={"orientation": "h", "y": 1.2, "x": 0},
    )
    st.plotly_chart(fig, width="stretch")
    with st.expander(f"All events ({len(timeline)})"):
        shown = timeline.assign(
            created_at=timeline["created_at"].map(lambda t: fmt_ts(t, tz)),
            as_of=timeline["as_of"].map(lambda t: fmt_ts(t, tz)),
            model_version=timeline["model_version"].map(lambda v: "" if v is None else f"v{v}"),
            # stored as a fraction (0.25 = 25 %); may be NULL when the drift check failed
            drift_share=pd.to_numeric(timeline["drift_share"]) * 100,
            on_time_pct_7d=pd.to_numeric(timeline["on_time_pct_7d"]),  # None before November 2026
        )
        st.dataframe(
            shown,
            hide_index=True,
            width="stretch",
            column_config={
                "model_mape_7d": st.column_config.NumberColumn(
                    "champion MAPE 7d", format="%.2f %%"
                ),
                "official_mape_7d": st.column_config.NumberColumn(
                    "official MAPE 7d (champion's hours)", format="%.2f %%"
                ),
                "on_time_pct_7d": st.column_config.NumberColumn(
                    "on time 7d (all versions)", format="%.0f %%"
                ),
                "drift_share": st.column_config.NumberColumn("drift share", format="%.0f %%"),
            },
        )


# --- Page ---
def main() -> None:
    st.set_page_config(page_title="Germany load forecast", page_icon="⚡", layout="wide")
    url = resolve_database_url()

    with st.sidebar:
        st.title("⚡ Germany load forecast")
        st.caption(
            "Day-ahead hourly load for Germany (SMARD region DE), scored live against the official grid-operator forecast."
        )
        tz = st.radio("Display times in", ["Europe/Berlin", "UTC"], horizontal=True)
        days = st.select_slider(
            "Accuracy window",
            options=[30, 60, 90, 180],
            value=90,
            format_func=lambda d: f"{d} days",
        )
        if st.button("Refresh data", width="stretch"):
            st.cache_data.clear()

    # The page is public, and a database error can name the server: the error goes to the log,
    # the page shows a fixed message. So everything that needs the database is read here.
    try:
        source = q.describe_database(url)
        head = load_headline(url)
        acc = load_accuracy(url, days)
        forecast = load_latest_forecast(url)
        monitoring = load_monitoring(url)
    except Exception:
        log.exception("could not read the database")
        st.error(DB_ERROR)
        st.stop()

    st.sidebar.caption(f"Source: {source} · cached {CACHE_TTL_SECONDS // 60} min")
    st.title("Germany day-ahead electricity load forecast")
    panel_headline(head, acc, tz)
    st.divider()
    panel_forecast(forecast, tz)
    st.divider()
    panel_accuracy(acc, head, days, tz)
    st.divider()
    panel_monitoring(monitoring, tz)


if __name__ == "__main__":  # streamlit runs the script as __main__
    main()
