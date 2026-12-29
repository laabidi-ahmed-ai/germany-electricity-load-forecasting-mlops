"""Retraining trigger + champion / challenger promotion (docs/design.md §6).

Any one of three triggers fires a retrain: the champion's rolling 7-day MAPE on its
live forecasts exceeds its horizon's limit (``MAPE_THRESHOLD_BY_HORIZON``: about 1.4x the
cross-validated MAPE - 3.5 % for day_ahead at 2.44 %, 4.0 % for d_plus_1 at 2.88 % -
because a harder task has a higher normal error) and the official forecast did no better
on the same hours (a week that is hard for both is not decay), or it exceeds
``error_ceiling_factor`` x the limit whatever the official forecast did (a backstop for a
broken model in a hard week); over 30 days the official forecast beats the model by more
than ``official_gap_pct``; or ``src.monitoring.drift`` flags dataset or prediction drift.

Champion / challenger, fair by construction: the holdout is data that arrived after
the champion's ``train_end`` (capped at ``holdout_days``); with fewer than
``min_holdout_hours`` the comparison is skipped, because a champion cannot be
dethroned on data it was trained on. The candidate is a LightGBM trained on everything
before the holdout, for the champion's horizon. It gets every input that today's feature code
builds and the horizon allows, the champion keeps the ones it was trained with: so this
comparison tests a new input too. Two gates, in this order:

1. the margin: its holdout MAE must be at least ``min_improvement_pct`` lower than the
   champion's (the anti-churn margin);
2. the CV gate: the expanding-window CV of the training recipe on all data must beat every
   seasonal-naive baseline on mean MAE (``CVResult.beats_all_baselines``) - the bar the
   first champion had to clear.

Failing either keeps the champion (decision ``kept``). Passing both, the recipe is refitted
on all data, logged with that CV report, registered and aliased. A dry run evaluates both
gates and stops there: ``promoted (dry-run)`` or ``kept (dry-run)``. Rollback:
``python -m src.models.registry --promote <old version>``.

What is evaluated is not exactly what is promoted. The holdout judges a candidate trained
*before* the holdout; the promoted model is the same recipe refitted on everything, holdout
included, so the holdout cannot judge it. The CV describes the recipe over the last year,
not the promoted object either. Neither is an out-of-sample test of the model that serves:
its first out-of-sample evidence is its own live record. The post-promotion check
(``src.monitoring.promotion``) is that test: on every pass, once the new champion has
``post_check_days`` complete target days of scored forecasts, it is compared with the
previous champion on the same hours and rolled back if its MAE is more than
``rollback_margin_pct`` higher. One verdict per automatic promotion; while it is pending no
new challenger is trained, and a pass that rolls back trains none either.

Cooldown (``src.monitoring.promotion``): after a real rejection, no new challenger for
``cooldown_days`` UTC calendar days, as long as the same champion serves (any promotion ends
it). A rollback starts one too. A fired trigger in that time still scores and records the
pass, with decision ``cooldown``. ``--force`` bypasses it, logged.

Every decision is logged to MLflow (tags ``stage=retrain``, ``decision``, ``reason``)
and to the ``monitoring_events`` table. ``--check-only`` and ``--dry-run`` report the
post-promotion verdict without acting on it.

CLI::

    python -m src.monitoring.retrain --check-only      # make monitor
    python -m src.monitoring.retrain                   # make retrain (acts only if triggered)
    python -m src.monitoring.retrain --force [--dry-run]   # also bypasses the cooldown
    python -m src.monitoring.retrain --once-per-day    # automatic runs: one a day, from 05:00 UTC
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd
from sqlalchemy.engine import Engine

from config.log import configure_logging
from src.data import db
from src.features.build_features import TARGET, build_features
from src.models import evaluate, registry, train
from src.models.baselines import baseline_factories
from src.models.registry import LoadedModel
from src.models.tracking import DEFAULT_EXPERIMENT, setup_mlflow
from src.monitoring import drift as drift_mod
from src.monitoring import performance as perf_mod
from src.monitoring import promotion
from src.monitoring.metrics import WindowMetrics, compute_metrics, improvement_pct, signed_pct
from src.observability import JobMetrics, job_metrics

log = logging.getLogger(__name__)


# 7-day MAPE above which the error trigger fires, per horizon: ~1.4x the CV MAPE. It fires
# only if the official forecast's MAPE on the same hours is no better than the model's, or
# if the MAPE is over error_ceiling_factor x this limit (backstop: 8.0 % D+1, 7.0 % day_ahead).
MAPE_THRESHOLD_BY_HORIZON: dict[str, float] = {"day_ahead": 3.5, "d_plus_1": 4.0}
DEFAULT_MAPE_THRESHOLD = 3.5


@dataclass(frozen=True)
class RetrainConfig:
    # error trigger (None = the champion's horizon limit from MAPE_THRESHOLD_BY_HORIZON)
    error_window_days: int = 7
    mape_threshold_pct: float | None = None
    # above this multiple of the limit the error trigger fires whatever the official forecast did
    error_ceiling_factor: float = 2.0
    # official-forecast trigger
    official_window_days: int = 30
    official_gap_pct: float = 15.0
    # drift trigger
    drift_window_days: int = drift_mod.DEFAULT_WINDOW_DAYS
    drift_share_threshold: float = drift_mod.DEFAULT_DRIFT_SHARE
    drift_column_threshold: float = drift_mod.DEFAULT_COLUMN_THRESHOLD
    # champion / challenger
    holdout_days: int = 14
    min_holdout_hours: int = 24 * 7
    min_improvement_pct: float = 3.0
    # no new challenger for this many UTC calendar days after a real rejection (0 = off)
    cooldown_days: int = promotion.DEFAULT_COOLDOWN_DAYS
    # post-promotion check: complete target days needed, the MAE margin (%) beyond which the
    # new champion is rolled back, and the days after which an unresolved check is closed
    post_check_days: int = promotion.DEFAULT_POST_CHECK_DAYS
    rollback_margin_pct: float = promotion.DEFAULT_ROLLBACK_MARGIN_PCT
    post_check_max_wait_days: int = promotion.DEFAULT_MAX_WAIT_DAYS
    lgbm_params: dict[str, Any] | None = None
    cv_n_splits: int = evaluate.DEFAULT_N_SPLITS
    cv_val_hours: int = evaluate.DEFAULT_VAL_HOURS
    cv_min_train_hours: int = evaluate.DEFAULT_MIN_TRAIN_HOURS


def mape_threshold(cfg: RetrainConfig, horizon_name: str) -> float:
    """An explicit ``cfg.mape_threshold_pct`` wins; otherwise the horizon's own limit."""
    if cfg.mape_threshold_pct is not None:
        return cfg.mape_threshold_pct
    return MAPE_THRESHOLD_BY_HORIZON.get(horizon_name, DEFAULT_MAPE_THRESHOLD)


DEFAULT_CONFIG = RetrainConfig()


@dataclass
class Check:
    name: str
    fired: bool
    value: float | None
    threshold: float
    detail: str


@dataclass
class TriggerDecision:
    as_of: pd.Timestamp
    champion_version: str
    checks: list[Check]
    performance: perf_mod.PerformanceReport | None
    drift: drift_mod.DriftReport | None
    drift_error: str | None = None

    @property
    def triggered(self) -> bool:
        return any(c.fired for c in self.checks)

    @property
    def reasons(self) -> list[str]:
        return [c.detail for c in self.checks if c.fired]

    def summary(self) -> str:
        lines = [
            f"Retrain triggers as of {self.as_of:%Y-%m-%d %H:%M}Z (champion v{self.champion_version}):"
        ]
        for c in self.checks:
            state = "FIRED" if c.fired else "ok   "
            val = "n/a" if c.value is None else f"{c.value:.2f}"
            lines.append(
                f"  [{state}] {c.name:<9} value={val:<8} threshold={c.threshold:<6} {c.detail}"
            )
        lines.append(f"  => RETRAIN {'TRIGGERED' if self.triggered else 'not triggered'}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "as_of": self.as_of.isoformat(),
            "champion_version": self.champion_version,
            "triggered": self.triggered,
            "reasons": self.reasons,
            "checks": [asdict(c) for c in self.checks],
            "performance": self.performance.to_dict() if self.performance else None,
            "drift": self.drift.to_dict() if self.drift else None,
            "drift_error": self.drift_error,
        }


# --- Trigger evaluation ---
def _unjudged(name: str, window: WindowMetrics | None, threshold: float) -> Check:
    """A performance check that cannot fire yet: too few scored hours in its window."""
    n = 0 if window is None else window.n_hours
    return Check(name, False, None, threshold, f"insufficient data ({n} scored hours)")


def evaluate_triggers(
    engine: Engine,
    champion: LoadedModel,
    cfg: RetrainConfig = DEFAULT_CONFIG,
    *,
    as_of: pd.Timestamp | None = None,
    frame: pd.DataFrame | None = None,
    drift_runner: drift_mod.Runner = drift_mod.run_evidently,
) -> TriggerDecision:
    as_of = db.to_utc(as_of) if as_of is not None else pd.Timestamp.now(tz="UTC").floor("h")
    checks: list[Check] = []

    # 1 + 2: live performance of the champion's stored forecasts
    perf = perf_mod.compute_report(
        engine,
        as_of=as_of,
        windows=(cfg.error_window_days, cfg.official_window_days),
        model_version=champion.version,
    )
    w_err = perf.window(cfg.error_window_days)
    limit = mape_threshold(cfg, champion.horizon.name)
    if w_err is not None and w_err.judged:
        # Over the limit counts only if the official forecast did no better on the same hours:
        # a week that is hard for both forecasts is weather, not model decay. Over the ceiling
        # it counts regardless, so a broken model in a hard week still fires.
        over = w_err.model_mape > limit
        over_ceiling = w_err.model_mape > cfg.error_ceiling_factor * limit
        official_ahead = w_err.official_mape <= w_err.model_mape
        if not over:
            case = "under the limit"
        elif over_ceiling:
            case = "over twice the limit"
        elif official_ahead:
            case = "official as good or better"
        else:
            case = "model still ahead"
        checks.append(
            Check(
                "error",
                fired=over_ceiling or (over and official_ahead),
                value=w_err.model_mape,
                threshold=limit,
                detail=(
                    f"{cfg.error_window_days}d MAPE {w_err.model_mape:.2f}% over {w_err.n_hours}h, "
                    f"official {w_err.official_mape:.2f}% on the same hours ({case})"
                ),
            )
        )
    else:
        checks.append(_unjudged("error", w_err, limit))

    w_off = perf.window(cfg.official_window_days)
    if w_off is not None and w_off.judged:
        if w_off.improvement_pct is None:
            # The official forecast made no error: any error of the model is over the limit.
            gap, fired, leader = None, w_off.model_mae > 0, "official exact on every hour"
        else:
            gap = -w_off.improvement_pct  # +x% = official is x% better than the model
            fired = gap > cfg.official_gap_pct
            leader = f"{'official' if gap > 0 else 'model'} better by {abs(gap):.1f}%"
        checks.append(
            Check(
                "official",
                fired=fired,
                value=gap,
                threshold=cfg.official_gap_pct,
                detail=(
                    f"{cfg.official_window_days}d: model MAE {w_off.model_mae:,.0f} vs official "
                    f"{w_off.official_mae:,.0f} MW over {w_off.n_hours}h ({leader})"
                ),
            )
        )
    else:
        checks.append(_unjudged("official", w_off, cfg.official_gap_pct))

    # 3: drift
    drift_report: drift_mod.DriftReport | None = None
    drift_error: str | None = None
    try:
        drift_report = drift_mod.compute_drift(
            engine,
            champion,
            as_of=as_of,
            window_days=cfg.drift_window_days,
            drift_share_threshold=cfg.drift_share_threshold,
            column_threshold=cfg.drift_column_threshold,
            frame=frame,
            runner=drift_runner,
        )
        checks.append(
            Check(
                "drift",
                fired=drift_report.flag,
                value=drift_report.share_drifted,
                threshold=cfg.drift_share_threshold,
                detail=(
                    f"{drift_report.n_drifted}/{drift_report.n_monitored} features drifted "
                    f"{drift_report.drifted_columns}; prediction drift "
                    f"{'YES' if drift_report.prediction_drift else 'no'}"
                ),
            )
        )
    except Exception as err:  # drift must never take the monitor down
        drift_error = str(err)
        log.exception("drift evaluation failed")
        checks.append(Check("drift", False, None, cfg.drift_share_threshold, f"error: {err}"))

    decision = TriggerDecision(as_of, champion.version, checks, perf, drift_report, drift_error)
    log.info("%s", decision.summary())
    return decision


# --- Champion / challenger ---
@dataclass
class ChallengerOutcome:
    decision: str  # promoted | kept | skipped
    reason: str
    champion_version: str
    challenger_version: str | None = None
    holdout_start: pd.Timestamp | None = None
    holdout_end: pd.Timestamp | None = None
    holdout_hours: int = 0
    champion_mae: float | None = None
    challenger_mae: float | None = None
    champion_mape: float | None = None
    challenger_mape: float | None = None
    improvement_pct: float | None = None
    training_run_id: str | None = None
    triggers: list[str] = field(default_factory=list)
    # CV gate: None = the CV did not run (skipped, or the margin already failed)
    cv_beats_all_baselines: bool | None = None
    cv_mae: dict[str, float] = field(default_factory=dict)  # mean CV MAE per model (MW)
    # cooldown: "none" | "held" (nothing trained) | "bypassed" (--force while active)
    cooldown: str = "none"
    cooldown_until: pd.Timestamp | None = None

    @property
    def cv_gate(self) -> str:
        """``passed`` | ``failed`` | ``not run``: the MLflow tag and the Datadog gauge."""
        if self.cv_beats_all_baselines is None:
            return "not run"
        return "passed" if self.cv_beats_all_baselines else "failed"

    def summary(self) -> str:
        lines = [f"Champion/challenger: {self.decision.upper()} - {self.reason}"]
        if self.champion_mae is not None:
            lines.append(
                f"  holdout {self.holdout_start:%Y-%m-%d} -> {self.holdout_end:%Y-%m-%d} "
                f"({self.holdout_hours}h): champion v{self.champion_version} MAE {self.champion_mae:,.0f} "
                f"({self.champion_mape:.2f}%) vs challenger MAE {self.challenger_mae:,.0f} "
                f"({self.challenger_mape:.2f}%) -> improvement {signed_pct(self.improvement_pct, '%')}"
            )
        if self.cv_mae:
            maes = ", ".join(f"{m} {v:,.0f}" for m, v in self.cv_mae.items())
            lines.append(f"  CV mean MAE (MW): {maes} -> CV gate {self.cv_gate}")
        if self.challenger_version:
            lines.append(f"  promoted challenger as v{self.challenger_version}")
        if self.cooldown == "bypassed":
            lines.append(f"  cooldown until {self.cooldown_until:%Y-%m-%d} bypassed by --force")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("holdout_start", "holdout_end", "cooldown_until"):
            if d[k] is not None:
                d[k] = d[k].isoformat()
        return d


def run_champion_challenger(
    engine: Engine,
    champion: LoadedModel,
    cfg: RetrainConfig = DEFAULT_CONFIG,
    *,
    as_of: pd.Timestamp | None = None,
    frame: pd.DataFrame | None = None,
    triggers: list[str] | None = None,
    dry_run: bool = False,
) -> ChallengerOutcome:
    frame = frame if frame is not None else build_features(engine, output=None)
    as_of = db.to_utc(as_of) if as_of is not None else frame.index.max()
    frame = frame[frame.index <= as_of]
    champion.check_features(list(frame.columns))

    train_end = champion.train_end
    if train_end is None:
        return ChallengerOutcome("skipped", "champion has no recorded train_end", champion.version)

    holdout = frame[frame.index > train_end]
    holdout = (
        holdout[holdout.index > holdout.index.max() - pd.Timedelta(days=cfg.holdout_days)]
        if not holdout.empty
        else holdout
    )
    if len(holdout) < cfg.min_holdout_hours:
        return ChallengerOutcome(
            "skipped",
            f"only {len(holdout)}h of data since the champion's train_end ({train_end:%Y-%m-%d %H:%M}Z); "
            f"need {cfg.min_holdout_hours}h for a fair out-of-time comparison",
            champion.version,
            holdout_hours=len(holdout),
            triggers=triggers or [],
        )

    # The challenger competes on the champion's horizon (same target, same information).
    horizon = champion.horizon
    candidate, cols = train.fit_model(
        frame[frame.index < holdout.index.min()], horizon, cfg.lgbm_params
    )
    champ_m = compute_metrics(holdout[TARGET], champion.predict(holdout))
    cand_m = compute_metrics(holdout[TARGET], candidate.predict(holdout[cols]))
    improvement = improvement_pct(champ_m["mae"], cand_m["mae"])

    outcome = ChallengerOutcome(
        decision=db.DECISION_KEPT,
        reason="",
        champion_version=champion.version,
        holdout_start=holdout.index.min(),
        holdout_end=holdout.index.max(),
        holdout_hours=len(holdout),
        champion_mae=champ_m["mae"],
        challenger_mae=cand_m["mae"],
        champion_mape=champ_m["mape"],
        challenger_mape=cand_m["mape"],
        improvement_pct=improvement,
        triggers=triggers or [],
    )
    suffix = " (dry-run)" if dry_run else ""  # a dry run's decision never counts as a real one
    if improvement is None or improvement < cfg.min_improvement_pct:  # None: an exact champion
        outcome.decision = f"{db.DECISION_KEPT}{suffix}"
        outcome.reason = (
            f"challenger improves MAE by {signed_pct(improvement, '%')} "
            f"< required {cfg.min_improvement_pct}% margin"
        )
        return outcome
    margin = f"challenger beats champion by {improvement:+.1f}% (>= {cfg.min_improvement_pct}%)"

    # The CV gate: the recipe that would be promoted must beat every baseline in the CV.
    cv = evaluate.cross_validate(
        frame,
        {**baseline_factories(horizon), train.MODEL_NAME: train.lightgbm_factory(cfg.lgbm_params)},
        horizon,
        n_splits=cfg.cv_n_splits,
        val_hours=cfg.cv_val_hours,
        min_train_hours=cfg.cv_min_train_hours,
    )
    outcome.cv_mae = {str(m): cv.mean(str(m)) for m in cv.summary.index}
    outcome.cv_beats_all_baselines = cv.beats_all_baselines()
    if not outcome.cv_beats_all_baselines:
        outcome.decision = f"{db.DECISION_KEPT}{suffix}"
        outcome.reason = f"{margin}, but its CV does not beat every baseline: {_cv_losses(cv)}"
        return outcome

    outcome.reason = f"{margin} and its CV beats every baseline"
    if dry_run:
        outcome.decision = "promoted (dry-run)"
        return outcome

    # Refit the winner on everything, log it exactly like `make train`, register, promote.
    final, final_cols = train.fit_model(frame, horizon, cfg.lgbm_params)
    run_id = train.log_training_run(
        final, final_cols, cv, horizon, frame, run_name="retrain_challenger"
    )
    mv = registry.register_run_model(run_id)
    registry.promote(mv.version, engine=engine)
    outcome.decision = db.DECISION_PROMOTED
    outcome.challenger_version = str(mv.version)
    outcome.training_run_id = run_id
    log.info("promoted challenger v%s (rollback: --promote %s)", mv.version, champion.version)
    return outcome


def _cv_losses(cv: evaluate.CVResult) -> str:
    """The baselines the recipe does not beat, with both mean MAEs (for the decision reason)."""
    model = train.MODEL_NAME
    if model not in cv.summary.index:  # beats_baselines() is then empty too
        return f"the challenger's recipe ({model}) was not scored by the CV"
    lost = [b for b, v in cv.beats_baselines().items() if not v["beats"]]
    if not lost:  # the recipe was scored, but no baseline was
        return "no baseline was scored"
    return "; ".join(f"{model} {cv.mean(model):,.0f} MW vs {b} {cv.mean(b):,.0f} MW" for b in lost)


def held_by_cooldown(
    cooldown: promotion.Cooldown, champion_version: str, triggers: list[str]
) -> ChallengerOutcome:
    """The outcome of a fired pass the cooldown holds: nothing trained, reason recorded."""
    return ChallengerOutcome(
        decision=db.DECISION_COOLDOWN,
        reason=f"cooldown: {cooldown.detail()}",
        champion_version=champion_version,
        triggers=triggers,
        cooldown="held",
        cooldown_until=cooldown.until,
    )


def post_promotion_hold(
    post: promotion.PostPromotionReport | None, post_error: Exception | None, *, force: bool
) -> str | None:
    """Why this pass must not train a challenger because of the post-promotion check, or None.

    A pass that rolled back never trains (one champion change per pass, even with
    ``--force``), whether or not its verdict could be recorded: the champion loaded at the
    start of the pass is no longer the champion. A pending or failed check holds new
    challengers until it is resolved, so there is at most one unverified champion;
    ``--force`` bypasses that.
    """
    if post is not None and post.rolled_back:
        return (
            f"v{post.new_version} was rolled back to v{post.previous_version} in this pass: "
            "no challenger in the same pass"
        )
    if force:
        return None
    if post_error is not None:
        return (
            f"the post-promotion check failed ({promotion.error_label(post_error)}): "
            "no new challenger until it runs"
        )
    if post is not None and post.pending:
        return (
            f"post-promotion check of v{post.new_version} is pending ({post.reason}): "
            "no new challenger until it is resolved"
        )
    return None


# --- Logging of decisions ---
def _kind_and_reason(
    decision: TriggerDecision, outcome: ChallengerOutcome | None
) -> tuple[str, str]:
    """``(kind, reason)`` of one monitoring pass, shared by the MLflow run and the DB event."""
    if outcome is not None:
        return db.EVENT_RETRAIN, outcome.reason
    return db.EVENT_CHECK, "; ".join(decision.reasons)


def log_decision(
    decision: TriggerDecision,
    outcome: ChallengerOutcome | None,
    cfg: RetrainConfig,
    *,
    experiment: str = DEFAULT_EXPERIMENT,
    post: promotion.PostPromotionReport | None = None,
) -> str:
    """One MLflow run per monitoring pass: triggers, metrics, decision and reason."""
    import mlflow

    setup_mlflow(experiment)
    kind, reason = _kind_and_reason(decision, outcome)
    with mlflow.start_run(run_name=f"{kind}_{decision.as_of:%Y%m%dT%H}") as run:
        mlflow.set_tags(
            {
                "stage": "retrain",
                "kind": kind,
                "champion_version": decision.champion_version,
                "triggered": str(decision.triggered),
                "decision": outcome.decision if outcome else "check-only",
                "reason": (reason or "no trigger")[:250],
                "cv_gate": outcome.cv_gate if outcome else "not run",
                "cooldown": outcome.cooldown if outcome else "none",
                "post_promotion": post.label if post else "not run",
            }
        )
        mlflow.log_params({f"cfg_{k}": v for k, v in asdict(cfg).items() if k != "lgbm_params"})
        mlflow.log_params({"as_of": decision.as_of.isoformat()})
        for c in decision.checks:
            mlflow.log_metric(f"check_{c.name}_fired", int(c.fired))
            if c.value is not None:
                mlflow.log_metric(f"check_{c.name}_value", c.value)
        if decision.drift is not None:
            mlflow.log_metrics(
                {
                    "drift_share": decision.drift.share_drifted,
                    "drift_n_drifted": decision.drift.n_drifted,
                    "drift_flag": int(decision.drift.flag),
                }
            )
        if outcome is not None and outcome.champion_mae is not None:
            mlflow.log_metrics(
                {
                    "holdout_hours": outcome.holdout_hours,
                    "champion_holdout_mae": outcome.champion_mae,
                    "challenger_holdout_mae": outcome.challenger_mae,
                    "champion_holdout_mape": outcome.champion_mape,
                    "challenger_holdout_mape": outcome.challenger_mape,
                    "promoted": int(outcome.decision.startswith("promoted")),
                }
            )
            if outcome.improvement_pct is not None:
                mlflow.log_metric("improvement_pct", outcome.improvement_pct)
        if outcome is not None and outcome.cv_beats_all_baselines is not None:
            mlflow.log_metric("cv_beats_all_baselines", int(outcome.cv_beats_all_baselines))
            mlflow.log_metrics({f"cv_{m}_mae_mean": v for m, v in outcome.cv_mae.items()})
        if post is not None and post.comparison is not None:
            c = post.comparison
            mlflow.log_metrics(
                {"post_promotion_days": c.n_days, "post_promotion_hours_compared": c.n_compared}
            )
            if c.improvement_pct is not None:
                mlflow.log_metrics(
                    {
                        "post_promotion_new_mae": c.new_mae,  # replayed, as the verdict uses
                        "post_promotion_previous_mae": c.previous_mae,
                        "post_promotion_improvement_pct": c.improvement_pct,
                        "post_promotion_new_live_mae": c.new_live_mae,  # information
                        "post_promotion_parity_hours": c.n_parity,
                    }
                )
        if post is not None:
            mlflow.log_dict(post.to_dict(), "post_promotion.json")
        mlflow.log_dict(decision.to_dict(), "trigger_decision.json")
        if outcome is not None:
            mlflow.log_dict(outcome.to_dict(), "challenger_outcome.json")
        return run.info.run_id


def record_event(
    engine: Engine,
    decision: TriggerDecision,
    outcome: ChallengerOutcome | None,
    cfg: RetrainConfig = DEFAULT_CONFIG,
    post: promotion.PostPromotionReport | None = None,
) -> int:
    w7 = decision.performance.window(cfg.error_window_days) if decision.performance else None
    kind, reason = _kind_and_reason(decision, outcome)
    return db.insert_monitoring_event(
        engine,
        as_of=decision.as_of.to_pydatetime(),
        kind=kind,
        triggered=decision.triggered,
        decision=outcome.decision if outcome else None,
        reason=reason or None,
        model_version=decision.champion_version,
        model_mape_7d=None if w7 is None else w7.model_mape,
        official_mape_7d=None if w7 is None else w7.official_mape,
        drift_share=None if decision.drift is None else decision.drift.share_drifted,
        details=json.dumps(
            {
                "decision": decision.to_dict(),
                "outcome": outcome.to_dict() if outcome else None,
                "post_promotion": post.to_dict() if post else None,
            },
            default=str,
        ),
    )


def report_metrics(
    metrics: JobMetrics,
    decision: TriggerDecision,
    outcome: ChallengerOutcome | None,
    post: promotion.PostPromotionReport | None = None,
) -> None:
    """Live accuracy and punctuality, drift, trigger states, the retrain decision and the
    post-promotion check, tagged by champion."""
    champion = f"v{decision.champion_version}"
    if decision.performance is not None:
        for w in decision.performance.windows:
            tags = {"window": f"{w.window_days}d", "model_version": champion}
            metrics.gauge("model.mape", w.model_mape, **tags)
            metrics.gauge("official.mape", w.official_mape, **tags)
            metrics.gauge("model.improvement_pct", w.improvement_pct, **tags)
            metrics.gauge("forecast.on_time_pct", w.on_time_pct, **tags)  # every version
    if decision.drift is not None:
        metrics.gauge("drift.share", decision.drift.share_drifted, model_version=champion)
    # The drift check never takes the monitor down, so its failure must be visible here.
    metrics.gauge("drift.unavailable", int(decision.drift is None), model_version=champion)
    for c in decision.checks:
        metrics.gauge("trigger.fired", int(c.fired), trigger=c.name, model_version=champion)
    held = outcome is not None and outcome.decision == db.DECISION_COOLDOWN
    # champion/challenger ran (0 when the cooldown held the pass: nothing was trained)
    metrics.gauge("retrain.ran", int(outcome is not None and not held), model_version=champion)
    # Sent on every pass as 0 or 1, so a monitor on them recovers on the next pass.
    cv_failed = outcome is not None and outcome.cv_gate == "failed"
    metrics.gauge("retrain.cv_gate_failed", int(cv_failed), model_version=champion)
    metrics.gauge("retrain.cooldown", int(held), model_version=champion)
    rolled_back = post is not None and post.rolled_back
    metrics.gauge("retrain.rolled_back", int(rolled_back), model_version=champion)
    pending = post is not None and post.pending
    metrics.gauge("post_promotion.pending", int(pending), model_version=champion)
    if post is not None and post.comparison is not None:
        gain = post.comparison.improvement_pct
        if gain is not None:  # new champion vs the previous one on the same hours
            metrics.gauge(
                "post_promotion.improvement_pct",
                gain,
                model_version=champion,
                previous_version=f"v{post.previous_version}",
            )
    if outcome is not None:  # promoted | kept | skipped; promoted and kept may be " (dry-run)"
        decision_tag = outcome.decision.split(" ")[0]
        dry_run = str("dry-run" in outcome.decision).lower()
        metrics.gauge(
            "retrain.promoted",
            int(outcome.decision == "promoted"),  # a dry-run promotion is not a real one
            decision=decision_tag,
            dry_run=dry_run,
        )


# --- CLI ---
def main(argv: list[str] | None = None) -> int:
    configure_logging()
    p = argparse.ArgumentParser(prog="python -m src.monitoring.retrain")
    p.add_argument("--check-only", action="store_true", help="evaluate triggers, never retrain")
    p.add_argument(
        "--force", action="store_true", help="run champion/challenger even if not triggered"
    )
    p.add_argument("--dry-run", action="store_true", help="never register / promote")
    p.add_argument("--as-of", default=None)
    p.add_argument(
        "--mape-threshold",
        type=float,
        default=None,
        help="override the error trigger (default: the champion's horizon limit)",
    )
    p.add_argument("--official-gap", type=float, default=RetrainConfig.official_gap_pct)
    p.add_argument("--drift-share", type=float, default=RetrainConfig.drift_share_threshold)
    p.add_argument("--drift-threshold", type=float, default=RetrainConfig.drift_column_threshold)
    p.add_argument("--holdout-days", type=int, default=RetrainConfig.holdout_days)
    p.add_argument("--min-improvement", type=float, default=RetrainConfig.min_improvement_pct)
    p.add_argument(
        "--cooldown-days",
        type=int,
        default=RetrainConfig.cooldown_days,
        help="no new challenger for this many UTC days after a rejected one (0 = off)",
    )
    p.add_argument(
        "--post-check-days",
        type=int,
        default=RetrainConfig.post_check_days,
        help="complete target days a new champion is scored on before its verdict",
    )
    p.add_argument(
        "--rollback-margin",
        type=float,
        default=RetrainConfig.rollback_margin_pct,
        help="roll a new champion back if its MAE is more than this %% above the previous one's",
    )
    p.add_argument("--no-mlflow", action="store_true")
    p.add_argument(
        "--once-per-day",
        action="store_true",
        help="skip if a monitoring pass was already recorded today (automatic runs)",
    )
    p.add_argument("--database-url", default=None)
    args = p.parse_args(argv)

    cfg = RetrainConfig(
        mape_threshold_pct=args.mape_threshold,
        official_gap_pct=args.official_gap,
        drift_share_threshold=args.drift_share,
        drift_column_threshold=args.drift_threshold,
        holdout_days=args.holdout_days,
        min_improvement_pct=args.min_improvement,
        cooldown_days=args.cooldown_days,
        post_check_days=args.post_check_days,
        rollback_margin_pct=args.rollback_margin,
    )
    with job_metrics("monitor") as metrics:
        engine = db.get_engine(args.database_url)
        db.init_db(engine)
        if args.once_per_day and db.happened_today(db.latest_event_at(engine)):
            print("Monitoring already ran today (since 05:00 UTC) - nothing to do.")
            metrics.gauge("monitor.skipped", 1)
            return 0
        champion = registry.load_champion(engine)
        as_of = pd.Timestamp(args.as_of) if args.as_of else None
        frame = build_features(engine, output=None)

        decision = evaluate_triggers(engine, champion, cfg, as_of=as_of, frame=frame)
        print(decision.performance.summary() if decision.performance else "no performance data")
        print()
        print(
            decision.drift.summary()
            if decision.drift
            else f"drift unavailable: {decision.drift_error}"
        )
        print()
        print(decision.summary())

        # The champion's own promotion first: its verdict decides what else this pass may do.
        record = registry.champion_record(engine)
        promoted_at = record["promoted_at"] if record else None
        post: promotion.PostPromotionReport | None = None
        post_error: Exception | None = None
        try:
            post = promotion.post_promotion_check(
                engine,
                champion,
                decision.as_of,
                days=cfg.post_check_days,
                margin_pct=cfg.rollback_margin_pct,
                max_wait_days=cfg.post_check_max_wait_days,
                champion_promoted_at=promoted_at,
                act=not (args.check_only or args.dry_run),
            )
            print()
            print(post.summary())
        except promotion.VerdictNotRecordedError as err:  # rolled back, but no event written
            post, post_error = err.report, err
            log.exception("post-promotion verdict could not be recorded")
            print()
            print(post.summary())
        except Exception as err:  # score and record the pass first; the job fails at the end
            post_error = err
            log.exception("post-promotion check failed")

        outcome: ChallengerOutcome | None = None
        if not args.check_only and (decision.triggered or args.force):
            triggers = decision.reasons or (["forced"] if args.force else [])
            hold = post_promotion_hold(post, post_error, force=args.force)
            # promoted_at: any promotion ends a cooldown (read before a rollback moved it)
            cooldown = promotion.cooldown_state(
                engine, decision.as_of, cfg.cooldown_days, champion.version, promoted_at
            )
            if hold is not None:
                outcome = ChallengerOutcome("skipped", hold, champion.version, triggers=triggers)
            elif cooldown.active and not args.force:
                outcome = held_by_cooldown(cooldown, champion.version, triggers)
            else:
                if cooldown.active:
                    log.warning("cooldown bypassed by --force: %s", cooldown.detail())
                outcome = run_champion_challenger(
                    engine,
                    champion,
                    cfg,
                    as_of=as_of,
                    frame=frame,
                    triggers=triggers,
                    dry_run=args.dry_run,
                )
                if cooldown.active:
                    outcome.cooldown = "bypassed"
                    outcome.cooldown_until = cooldown.until
            print()
            print(outcome.summary())
        elif not args.check_only:
            print("\nNo trigger fired - champion kept, nothing retrained.")

        record_event(engine, decision, outcome, cfg, post)
        report_metrics(metrics, decision, outcome, post)
        if not args.no_mlflow:
            print(f"\nMLflow run: {log_decision(decision, outcome, cfg, post=post)}")
        if post_error is not None:  # everything else is recorded: now fail the job
            raise RuntimeError(f"post-promotion check failed: {post_error}") from post_error
    return 0


if __name__ == "__main__":
    sys.exit(main())
