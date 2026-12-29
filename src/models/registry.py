"""Model registry: MLflow keeps the lineage, the database keeps the serving copy.

The MLflow Model Registry (``germany-load-day-ahead``, alias ``champion``) links every
version to its training run. Its model files, however, live on whichever runner
trained them, so ``promote(version)`` also zips the pyfunc bundle into the
``model_artifacts`` table and flags it ``is_champion``. ``load_champion(engine)`` reads
only that table, which is why the forecast job, the API and the monitor need nothing
but ``DATABASE_URL`` (see docs/cloud-setup.md). Rollback is ``promote(<old version>)``.
``load_version(engine, version)`` loads any version still exported there (the last
``KEEP_EXPORTED_VERSIONS``), e.g. the previous champion for the post-promotion check.

Loaded bundles are unpacked into a local cache, one folder per version. Version numbers
are only unique within one registry, so each folder records the SHA-256 of the bundle it
holds and is rebuilt when the database's bundle differs (a laptop that has loaded "v2"
from a local SQLite store must not reuse it for production's v2).

CLI (``make register``)::

    python -m src.models.registry --promote-latest      # latest training run -> champion
    python -m src.models.registry --run-id <id>         # a specific run -> champion
    python -m src.models.registry --promote <version>   # move the alias (+ DB pointer)
    python -m src.models.registry --show
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import shutil
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.engine import Engine

from config.log import configure_logging
from config.settings import PROJECT_ROOT
from src.data import db
from src.features.horizons import HORIZONS, Horizon, select_features
from src.models.tracking import DEFAULT_EXPERIMENT, setup_mlflow

log = logging.getLogger(__name__)

REGISTERED_MODEL_NAME = "germany-load-day-ahead"
CHAMPION_ALIAS = "champion"
KEEP_EXPORTED_VERSIONS = 5
MODEL_CACHE_DIR = PROJECT_ROOT / "data" / "models"
CACHE_MARKER = ".bundle_sha256"  # in each cached version folder: the bundle it was unpacked from

_METRIC_KEYS = (
    "lightgbm_mae_mean",
    "lightgbm_rmse_mean",
    "lightgbm_mape_mean",
    "seasonal_naive_168_mae_mean",
    "seasonal_naive_24_mae_mean",
    "seasonal_naive_48_mae_mean",
    "beats_all_baselines",
)


class CorruptBundleError(ValueError):
    """An exported bundle does not match its recorded SHA-256: it will not load, ever."""


@dataclass
class LoadedModel:
    """A model ready to predict on a feature frame (loaded from the database export)."""

    name: str
    version: str
    alias: str | None
    run_id: str | None
    features: list[str]
    horizon: Horizon
    pyfunc: Any
    train_start: pd.Timestamp | None = None
    train_end: pd.Timestamp | None = None
    metrics: dict[str, float] | None = None
    bundle_sha256: str | None = None  # of the export it was loaded from (serving compares it)

    @property
    def version_label(self) -> str:
        return f"{self.name}:v{self.version}"

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.features if c not in X.columns]
        if missing:
            raise ValueError(f"feature frame is missing model inputs: {missing}")
        return np.asarray(self.pyfunc.predict(X[self.features]), dtype="float64")

    def check_features(self, columns: list[str]) -> None:
        """Refuse a frame that lacks one of the model's inputs.

        Only columns the horizon allows count, so a model whose input is a load column too
        recent for its horizon is refused even if the frame has that column: this guard stops
        leakage. Other columns and another order are fine, because ``predict`` picks the inputs
        by name. So a model trained before a new feature existed keeps working next to it.
        """
        allowed = select_features(columns, self.horizon)
        missing = [c for c in self.features if c not in allowed]
        if missing:
            raise ValueError(
                f"train/serve feature mismatch: {self.version_label} needs {missing}, not among "
                f"the columns allowed for {self.horizon.name}: {allowed}"
            )
        unused = [c for c in allowed if c not in self.features]
        if unused:
            log.info("%s was trained without these columns: %s", self.version_label, unused)


# --- MLflow side: register / alias / load a version ---
def register_run_model(
    run_id: str, *, name: str = REGISTERED_MODEL_NAME, experiment: str = DEFAULT_EXPERIMENT
) -> Any:
    """Create a new registered-model version from ``runs:/<run_id>/model``."""
    import mlflow

    setup_mlflow(experiment)
    client = mlflow.MlflowClient()
    run = client.get_run(run_id)
    mv = mlflow.register_model(f"runs:/{run_id}/model", name)
    for key in ("horizon", "model"):
        if key in run.data.tags:
            client.set_model_version_tag(name, mv.version, key, run.data.tags[key])
    for key in ("lightgbm_mae_mean", "lightgbm_mape_mean", "beats_all_baselines"):
        if key in run.data.metrics:
            client.set_model_version_tag(name, mv.version, key, f"{run.data.metrics[key]:.4g}")
    log.info("registered %s version %s from run %s", name, mv.version, run_id)
    return mv


def latest_training_run_id(experiment: str = DEFAULT_EXPERIMENT) -> str:
    """Most recent run tagged ``stage=training`` in the experiment."""
    import mlflow

    setup_mlflow(experiment)
    client = mlflow.MlflowClient()
    exp = client.get_experiment_by_name(experiment)  # created by setup_mlflow if missing
    runs = client.search_runs(
        [exp.experiment_id],
        filter_string="tags.stage = 'training'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise LookupError("no training runs found - run `make train` first")
    return runs[0].info.run_id


# --- DB side: export / champion pointer / load ---
def export_model_version(
    engine: Engine,
    version: str | int,
    *,
    name: str = REGISTERED_MODEL_NAME,
    experiment: str = DEFAULT_EXPERIMENT,
) -> dict[str, Any]:
    """Zip the MLflow pyfunc bundle of ``version`` into ``model_artifacts`` (idempotent)."""
    import mlflow

    setup_mlflow(experiment)
    client = mlflow.MlflowClient()
    mv = client.get_model_version(name, str(version))
    horizon = _known_horizon(mv.tags.get("horizon"), f"{name} v{mv.version} (its MLflow tag)")
    local_dir = Path(mlflow.artifacts.download_artifacts(f"models:/{name}/{mv.version}"))
    # The MLmodel file carries the signature; no need to deserialize LightGBM for it.
    mlmodel = mlflow.models.Model.load(str(local_dir))
    features = _features_from_signature(mlmodel, f"{name} v{mv.version}")
    train_start, train_end, metrics = _run_metadata(mv.run_id)

    bundle = _zip_dir(local_dir)
    row = {
        "name": name,
        "version": str(mv.version),
        "run_id": mv.run_id,
        "horizon": horizon.name,
        "features": json.dumps(features),
        "train_start": None if train_start is None else train_start.to_pydatetime(),
        "train_end": None if train_end is None else train_end.to_pydatetime(),
        "metrics": json.dumps(metrics) if metrics else None,
        "bundle": bundle,
        "bundle_sha256": hashlib.sha256(bundle).hexdigest(),
        "bundle_bytes": len(bundle),
    }
    db.store_model_artifact(engine, **row)
    log.info("exported %s v%s to the database (%.1f MB)", name, mv.version, len(bundle) / 1e6)
    return row


def promote(
    version: str | int,
    *,
    engine: Engine | None = None,
    alias: str = CHAMPION_ALIAS,
    name: str = REGISTERED_MODEL_NAME,
    experiment: str = DEFAULT_EXPERIMENT,
    keep_versions: int = KEEP_EXPORTED_VERSIONS,
) -> None:
    """Make ``version`` the champion: DB export + MLflow alias + DB pointer. Rollback = same call.

    The DB pointer is what serving reads, so it moves last: if the alias step fails, nothing
    changes; if the pointer step fails, the alias is put back.
    """
    import mlflow

    engine = engine or db.get_engine()
    setup_mlflow(experiment)
    if db.get_model_artifact(engine, name, str(version)) is None:
        export_model_version(engine, version, name=name, experiment=experiment)
    client = mlflow.MlflowClient()
    # Read the alias map rather than catching a lookup error: a missing alias is simply
    # absent here, so any MLflow error propagates before anything moves (treating a
    # transient failure as "no alias" would later delete the real champion alias).
    previous: str | None = client.get_registered_model(name).aliases.get(alias)
    client.set_registered_model_alias(name, alias, str(version))
    try:
        db.set_champion(engine, name, str(version))
    except Exception:
        try:
            if previous is not None:
                client.set_registered_model_alias(name, alias, previous)
            else:
                client.delete_registered_model_alias(name, alias)
        except Exception:
            log.exception(
                "DB and MLflow now disagree: %s@%s points at version %s but the DB champion "
                "did not move (alias was on %s) - promote again or fix the alias by hand",
                name,
                alias,
                version,
                previous or "(none)",
            )
        raise
    pruned = db.prune_model_artifacts(engine, name, keep=keep_versions)
    log.info("%s@%s -> version %s (pruned %d old exports)", name, alias, version, pruned)


def champion_record(engine: Engine, *, name: str = REGISTERED_MODEL_NAME) -> dict[str, Any] | None:
    """The DB row of the current champion without loading the model (None if not promoted)."""
    return db.get_model_artifact(engine, name, champion=True)


def load_champion(
    engine: Engine | None = None,
    *,
    name: str = REGISTERED_MODEL_NAME,
    cache_dir: Path = MODEL_CACHE_DIR,
) -> LoadedModel:
    """Load the champion from the database export (works on any machine with DATABASE_URL)."""
    engine = engine or db.get_engine()
    row = champion_record(engine, name=name)
    if row is None:
        raise LookupError(
            f"no champion exported for {name!r} - "
            "run `python -m src.models.registry --promote-latest` first"
        )
    return _load_export(row, cache_dir)


def load_version(
    engine: Engine,
    version: str | int,
    *,
    name: str = REGISTERED_MODEL_NAME,
    cache_dir: Path = MODEL_CACHE_DIR,
) -> LoadedModel:
    """Load any exported version from the database, champion or not.

    Raises ``LookupError`` when the version has no export (never promoted, or pruned: only
    the last ``KEEP_EXPORTED_VERSIONS`` are kept) or a horizon this code does not know.
    """
    row = db.get_model_artifact(engine, name, str(version))
    if row is None:
        raise LookupError(
            f"{name} v{version} is not exported in the database (never promoted, or pruned: "
            f"the last {KEEP_EXPORTED_VERSIONS} exports are kept)"
        )
    return _load_export(row, cache_dir)


def _load_export(row: dict[str, Any], cache_dir: Path) -> LoadedModel:
    """A ``model_artifacts`` row -> a model ready to predict, unpacked into ``cache_dir``."""
    import mlflow

    name = row["name"]
    if hashlib.sha256(row["bundle"]).hexdigest() != row["bundle_sha256"]:
        raise CorruptBundleError(f"corrupt model bundle for {name} v{row['version']}")
    horizon = _known_horizon(row["horizon"], f"{name} v{row['version']}")

    target = Path(cache_dir) / name / f"v{row['version']}"
    marker = target / CACHE_MARKER
    cached = marker.read_text(encoding="utf-8").strip() if marker.exists() else None
    if cached != row["bundle_sha256"] or not (target / "MLmodel").exists():
        if target.exists():  # another registry's version with this number, or an old cache
            shutil.rmtree(target)
        target.mkdir(parents=True)
        with zipfile.ZipFile(io.BytesIO(row["bundle"])) as zf:
            zf.extractall(target)
        marker.write_text(row["bundle_sha256"], encoding="utf-8")
    pyfunc = mlflow.pyfunc.load_model(str(target))
    features = json.loads(row["features"])
    log.info(
        "loaded %s v%s%s from the database (%d features)",
        name,
        row["version"],
        " (champion)" if row["is_champion"] else "",
        len(features),
    )
    return LoadedModel(
        name=name,
        version=str(row["version"]),
        alias=CHAMPION_ALIAS if row["is_champion"] else None,
        run_id=row["run_id"],
        features=features,
        horizon=horizon,
        pyfunc=pyfunc,
        train_start=_utc_or_none(row["train_start"]),
        train_end=_utc_or_none(row["train_end"]),
        metrics=json.loads(row["metrics"]) if row["metrics"] else None,
        bundle_sha256=row["bundle_sha256"],
    )


# --- helpers ---
def _known_horizon(horizon: str | None, label: str) -> Horizon:
    """The horizon a version was trained for. An unknown one is an error, never a default: the
    model would forecast the wrong hours."""
    if horizon not in HORIZONS:
        raise LookupError(f"{label}: unknown horizon {horizon!r} (known: {', '.join(HORIZONS)})")
    return HORIZONS[horizon]


def _features_from_signature(mlmodel: Any, label: str) -> list[str]:
    schema = mlmodel.get_input_schema()
    if schema is None or not schema.input_names():
        raise ValueError(f"{label} has no input signature - cannot recover features")
    return list(schema.input_names())


def _run_metadata(
    run_id: str | None, *, experiment: str = DEFAULT_EXPERIMENT
) -> tuple[pd.Timestamp | None, pd.Timestamp | None, dict[str, float]]:
    if run_id is None:
        return None, None, {}
    import mlflow

    setup_mlflow(experiment)
    data = mlflow.MlflowClient().get_run(run_id).data
    metrics = {k: float(v) for k, v in data.metrics.items() if k in _METRIC_KEYS}
    return (
        _utc_or_none(data.params.get("train_start")),
        _utc_or_none(data.params.get("train_end")),
        metrics,
    )


def _utc_or_none(value: Any) -> pd.Timestamp | None:
    if value is None or value == "" or (isinstance(value, float) and np.isnan(value)):
        return None
    return db.to_utc(value)


def _zip_dir(directory: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in sorted(directory.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(directory).as_posix())
    return buf.getvalue()


# --- CLI ---
def main(argv: list[str] | None = None) -> int:
    configure_logging()
    p = argparse.ArgumentParser(prog="python -m src.models.registry")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--promote-latest", action="store_true", help="register latest training run + promote"
    )
    g.add_argument("--run-id", help="register this run's model + promote")
    g.add_argument("--promote", metavar="VERSION", help="move the champion to VERSION")
    g.add_argument("--show", action="store_true", help="print the current champion")
    p.add_argument("--name", default=REGISTERED_MODEL_NAME)
    p.add_argument("--database-url", default=None)
    args = p.parse_args(argv)

    engine = db.get_engine(args.database_url)
    db.init_db(engine)
    if args.show:
        row = champion_record(engine, name=args.name)
        if row is None:
            print("no champion")
        else:
            print(
                f"{args.name}@champion = v{row['version']} (run {row['run_id']}, "
                f"trained to {row['train_end']}, {row['bundle_bytes'] / 1e6:.1f} MB, "
                f"promoted {row['promoted_at']})"
            )
        return 0
    if args.promote:
        promote(args.promote, engine=engine, name=args.name)
    else:
        run_id = args.run_id or latest_training_run_id()
        mv = register_run_model(run_id, name=args.name)
        promote(mv.version, engine=engine, name=args.name)
    row = champion_record(engine, name=args.name)
    print(f"{args.name}@champion = v{row['version']} (run {row['run_id']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
