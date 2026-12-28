"""Time-series cross-validation and the CV report.

Expanding-window CV (``src.features.build_features.expanding_window_splits``): the
last ``n_splits`` blocks of ``val_hours`` are validation folds, oldest first, and each
fold trains on everything before it - never a random split. Every model in a run sees
the same folds and the same horizon-valid columns (``src.features.horizons``). MAE,
RMSE and MAPE are reported per fold and averaged, and the report states whether
LightGBM beats both seasonal-naive baselines on mean MAE.

The command line lives in ``src.models.train``; ``--cv-only`` prints this report
without fitting the final model (``make evaluate``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd

from src.features.build_features import TARGET, expanding_window_splits
from src.features.horizons import DAY_AHEAD, Horizon, select_features
from src.monitoring.metrics import compute_metrics, improvement_pct, signed_pct

log = logging.getLogger(__name__)

DEFAULT_N_SPLITS = 12
DEFAULT_VAL_HOURS = 24 * 30  # one-month folds -> 12 folds = the last year
DEFAULT_MIN_TRAIN_HOURS = 24 * 365

METRICS = ("mae", "rmse", "mape")
CHALLENGER_NAME = "lightgbm"


class Model(Protocol):
    name: str

    def fit(self, X: pd.DataFrame, y: pd.Series) -> Any: ...
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...
    def get_params(self) -> dict[str, Any]: ...


ModelFactory = Callable[[], Model]


# --- Cross-validation ---
@dataclass
class CVResult:
    horizon: str
    features: list[str]
    config: dict[str, Any]
    folds: pd.DataFrame  # fold, model, val_start, val_end, n_train, n_val, mae, rmse, mape
    summary: pd.DataFrame = field(init=False)  # index=model; <metric>_mean / <metric>_std

    def __post_init__(self) -> None:
        agg = self.folds.groupby("model")[list(METRICS)].agg(["mean", "std"])
        agg.columns = [f"{m}_{s}" for m, s in agg.columns]
        # Keep first-seen model order (baselines first, challenger last).
        order = list(dict.fromkeys(self.folds["model"]))
        self.summary = agg.loc[order]

    def mean(self, model: str, metric: str = "mae") -> float:
        return float(self.summary.loc[model, f"{metric}_mean"])

    def beats_baselines(
        self,
        challenger: str = CHALLENGER_NAME,
        baselines: tuple[str, ...] | None = None,
        metric: str = "mae",
    ) -> dict[str, dict[str, Any]]:
        """Per baseline (default: every other model in the CV): is the challenger better?"""
        out: dict[str, dict[str, Any]] = {}
        if challenger not in self.summary.index:
            return out
        c = self.mean(challenger, metric)
        if baselines is None:
            baselines = tuple(m for m in self.summary.index if m != challenger)
        for b in baselines:
            if b not in self.summary.index:
                continue
            bv = self.mean(b, metric)
            out[b] = {"beats": bool(c < bv), "improvement_pct": improvement_pct(bv, c)}
        return out

    def beats_all_baselines(self, metric: str = "mae") -> bool:
        comp = self.beats_baselines(metric=metric)
        return bool(comp) and all(v["beats"] for v in comp.values())


def cross_validate(
    df: pd.DataFrame,
    factories: dict[str, ModelFactory],
    horizon: Horizon = DAY_AHEAD,
    *,
    n_splits: int = DEFAULT_N_SPLITS,
    val_hours: int = DEFAULT_VAL_HOURS,
    min_train_hours: int = DEFAULT_MIN_TRAIN_HOURS,
) -> CVResult:
    """Fit/score every model on every expanding-window fold with horizon-valid features."""
    features = select_features(df.columns, horizon)
    if not features:
        raise ValueError(f"no usable features for horizon {horizon.name}")
    df = df.sort_index()
    config = {
        "n_splits": n_splits,
        "val_hours": val_hours,
        "min_train_hours": min_train_hours,
    }
    log.info(
        "CV %s: %s | %d features | models=%s", horizon.name, config, len(features), list(factories)
    )

    rows: list[dict[str, Any]] = []
    folds = expanding_window_splits(
        df,
        n_splits=n_splits,
        val_hours=val_hours,
        min_train_hours=min_train_hours,
    )
    for k, (train, val) in enumerate(folds):
        X_tr, y_tr = train[features], train[TARGET]
        X_va, y_va = val[features], val[TARGET]
        for name, factory in factories.items():
            model = factory()
            model.fit(X_tr, y_tr)
            m = compute_metrics(y_va, model.predict(X_va))
            rows.append(
                {
                    "fold": k,
                    "model": name,
                    "val_start": val.index.min(),
                    "val_end": val.index.max(),
                    "n_train": len(train),
                    "n_val": len(val),
                    **m,
                }
            )
            log.info(
                "fold %2d %-18s %s -> %s  MAE=%8.1f RMSE=%8.1f MAPE=%5.2f%%",
                k,
                name,
                val.index.min().date(),
                val.index.max().date(),
                m["mae"],
                m["rmse"],
                m["mape"],
            )
    return CVResult(horizon.name, features, config, pd.DataFrame(rows))


# --- Reporting ---
def format_report(cv: CVResult) -> str:
    """Markdown: per-fold table, mean ± std per model, and the baseline verdict."""
    lines = [
        f"## Expanding-window CV - horizon: {cv.horizon}",
        f"config: {cv.config} | {len(cv.features)} features",
        "",
        "### Per fold",
        "",
        "| fold | validation window | model | MAE (MW) | RMSE (MW) | MAPE (%) |",
        "|---:|---|---|---:|---:|---:|",
    ]
    for r in cv.folds.itertuples(index=False):
        window = f"{r.val_start.date()} -> {r.val_end.date()}"
        lines.append(
            f"| {r.fold} | {window} | {r.model} | {r.mae:,.0f} | {r.rmse:,.0f} | {r.mape:.2f} |"
        )
    lines += [
        "",
        "### Mean over folds (± std)",
        "",
        "| model | MAE (MW) | RMSE (MW) | MAPE (%) |",
        "|---|---:|---:|---:|",
    ]
    for model, r in cv.summary.iterrows():
        lines.append(
            f"| {model} | {r.mae_mean:,.0f} ± {r.mae_std:,.0f} | "
            f"{r.rmse_mean:,.0f} ± {r.rmse_std:,.0f} | {r.mape_mean:.2f} ± {r.mape_std:.2f} |"
        )
    comp = cv.beats_baselines()
    if comp:
        lines += ["", "### Verdict (mean MAE)", ""]
        for b, v in comp.items():
            word = "beats" if v["beats"] else "does NOT beat"
            lines.append(
                f"- {CHALLENGER_NAME} **{word}** {b}: "
                f"{cv.mean(CHALLENGER_NAME):,.0f} vs {cv.mean(b):,.0f} MW "
                f"({signed_pct(v['improvement_pct'], '%')} MAE reduction)"
            )
        verdict = "YES" if cv.beats_all_baselines() else "NO"
        lines.append(f"- **{CHALLENGER_NAME} beats both seasonal-naive baselines: {verdict}**")
    return "\n".join(lines)


def log_cv_metrics(cv: CVResult) -> None:
    """Log per-fold (step = fold) and mean/std metrics of every model to the active MLflow run."""
    import mlflow

    for r in cv.folds.itertuples(index=False):
        mlflow.log_metrics({f"{r.model}_{m}": getattr(r, m) for m in METRICS}, step=int(r.fold))
    for model, r in cv.summary.iterrows():
        mlflow.log_metrics({f"{model}_{col}": float(r[col]) for col in cv.summary.columns})
    for b, v in cv.beats_baselines().items():
        if v["improvement_pct"] is not None:
            mlflow.log_metric(f"{CHALLENGER_NAME}_vs_{b}_improvement_pct", v["improvement_pct"])
    if CHALLENGER_NAME in cv.summary.index:
        mlflow.log_metric("beats_all_baselines", int(cv.beats_all_baselines()))
