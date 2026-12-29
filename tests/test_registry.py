"""Model registry tests: MLflow lineage + DB champion export (temporary SQLite stores, offline).

One training run, one registered + promoted version and one data DB are built once per
module (training is the slow part). Every test starts from at least that state and asserts
only relative facts, so the tests pass in any order and in isolation.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from config.settings import get_settings
from src.data import db
from src.features.horizons import D_PLUS_1, DAY_AHEAD, select_features
from src.models import evaluate, registry, train
from src.models.baselines import baseline_factories
from tests.conftest import FAST_LGBM, fake_loaded_model, synthetic_frame


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    root = tmp_path_factory.mktemp("registry")
    return {
        "uri": f"sqlite:///{(root / 'mlflow.db').as_posix()}",
        "db_url": f"sqlite:///{(root / 'data.db').as_posix()}",
        "cache": root / "model-cache",
        "frame": synthetic_frame(days=40),
    }


@pytest.fixture
def env(store, monkeypatch):
    """Point settings at the module store and make sure the base state exists."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", store["uri"])
    monkeypatch.setenv("DATABASE_URL", store["db_url"])
    get_settings.cache_clear()
    if "engine" not in store:
        store["engine"] = db.get_engine(store["db_url"])
        db.init_db(store["engine"])
        df = store["frame"]
        cv = evaluate.cross_validate(
            df,
            {**baseline_factories(DAY_AHEAD), "lightgbm": train.lightgbm_factory(FAST_LGBM)},
            DAY_AHEAD,
            n_splits=2,
            val_hours=24,
            min_train_hours=200,
        )
        model, cols = train.fit_model(df, DAY_AHEAD, FAST_LGBM)
        store["run_id"] = train.log_training_run(model, cols, cv, DAY_AHEAD, df)
        store["cols"] = cols
        store["model"] = model
        mv = registry.register_run_model(store["run_id"])
        registry.promote(mv.version, engine=store["engine"])
    yield store
    get_settings.cache_clear()


def alias_version(name: str = registry.REGISTERED_MODEL_NAME) -> str:
    """The MLflow version behind ``name@champion`` (read straight from MLflow)."""
    import mlflow

    return mlflow.MlflowClient().get_model_version_by_alias(name, registry.CHAMPION_ALIAS).version


def test_no_champion_before_promotion(env) -> None:
    import mlflow
    from mlflow.exceptions import MlflowException

    engine = env["engine"]
    with pytest.raises(MlflowException):
        mlflow.MlflowClient().get_model_version_by_alias("fresh-model-name", "champion")
    assert registry.champion_record(engine, name="fresh-model-name") is None
    with pytest.raises(LookupError, match="promote-latest"):
        registry.load_champion(engine, name="fresh-model-name")


def test_register_promote_export_and_load_from_db(env) -> None:
    engine = env["engine"]
    mv = registry.register_run_model(env["run_id"])
    assert mv.name == registry.REGISTERED_MODEL_NAME and mv.run_id == env["run_id"]

    registry.promote(mv.version, engine=engine)

    # MLflow alias moved ...
    assert alias_version() == mv.version
    # ... and the version is exported + flagged in the DB with its metadata.
    row = registry.champion_record(engine)
    assert row["version"] == str(mv.version) and row["run_id"] == env["run_id"]
    assert json.loads(row["features"]) == env["cols"]
    assert row["horizon"] == "day_ahead"
    assert row["train_end"] is not None and row["bundle_bytes"] > 10_000
    assert "lightgbm_mae_mean" in json.loads(row["metrics"])

    # Load from the DB into a fresh cache dir (= a fresh runner) and compare predictions.
    champ = registry.load_champion(engine, cache_dir=env["cache"])
    assert champ.version == str(mv.version)
    assert champ.features == select_features(env["frame"].columns, DAY_AHEAD)
    assert "load_lag_1" not in champ.features
    assert champ.train_end is not None and champ.train_start < champ.train_end
    assert champ.metrics["beats_all_baselines"] == 1.0

    df = env["frame"]
    np.testing.assert_allclose(
        champ.predict(df.head(20)), env["model"].predict(df.head(20)), rtol=1e-6
    )
    # The exported bundle is the very model MLflow holds for that version.
    import mlflow

    via_mlflow = mlflow.pyfunc.load_model(f"models:/{registry.REGISTERED_MODEL_NAME}/{mv.version}")
    np.testing.assert_allclose(
        champ.predict(df.tail(20)), via_mlflow.predict(df.tail(20)[champ.features])
    )

    champ.check_features(list(df.columns))
    with pytest.raises(ValueError, match="mismatch"):
        champ.check_features([c for c in df.columns if c != "hour"])
    with pytest.raises(ValueError, match="missing model inputs"):
        champ.predict(df.drop(columns=["load_lag_24"]))


def test_check_features_refuses_only_an_input_it_cannot_use(caplog) -> None:
    """A D+1 model needs its inputs among the columns that D+1 allows; the rest is free."""
    caplog.set_level("INFO", logger=registry.log.name)
    model = fake_loaded_model(["load_lag_48", "hour"], version="3", horizon=D_PLUS_1)
    model.check_features(["hour", "load_mw", "load_lag_48"])  # another order
    assert caplog.messages == []
    # An extra column is named once. load_lag_24 is not: D+1 does not allow it anyway.
    model.check_features(["load_lag_24", "load_lag_48", "hour", "is_bridge_day"])
    assert caplog.messages == [
        "germany-load-day-ahead:v3 was trained without these columns: ['is_bridge_day']"
    ]

    with pytest.raises(ValueError, match=r"feature mismatch: \S+:v3 needs \['hour'\], not among"):
        model.check_features(["load_lag_48", "is_bridge_day"])
    leaking = fake_loaded_model(["load_lag_24", "hour"], version="4", horizon=D_PLUS_1)
    with pytest.raises(ValueError, match=r":v4 needs \['load_lag_24'\], .* allowed for d_plus_1:"):
        leaking.check_features(["load_lag_24", "load_lag_48", "hour"])


def test_loading_uses_the_cache_and_detects_corruption(env) -> None:
    engine = env["engine"]
    cache = env["cache"]
    row = registry.champion_record(engine)
    registry.load_champion(engine, cache_dir=cache)
    assert (cache / registry.REGISTERED_MODEL_NAME / f"v{row['version']}" / "MLmodel").exists()
    registry.load_champion(engine, cache_dir=cache)  # second load: cache hit, no error

    from sqlalchemy import update

    where = (db.ModelArtifact.name == row["name"], db.ModelArtifact.version == row["version"])
    with engine.begin() as conn:
        conn.execute(update(db.ModelArtifact).where(*where).values(bundle_sha256="0" * 64))
    with pytest.raises(ValueError, match="corrupt"):
        registry.load_champion(engine, cache_dir=cache)
    with engine.begin() as conn:  # restore
        conn.execute(
            update(db.ModelArtifact)
            .where(*where)
            .values(bundle_sha256=hashlib.sha256(row["bundle"]).hexdigest())
        )


def test_load_version_loads_a_non_champion_export(env, tmp_path) -> None:
    """The previous champion stays loadable from the database after it is demoted."""
    engine = env["engine"]
    old = registry.champion_record(engine)["version"]
    mv = registry.register_run_model(env["run_id"])
    registry.promote(mv.version, engine=engine)

    previous = registry.load_version(engine, old, cache_dir=tmp_path)
    assert previous.version == old and previous.alias is None
    assert previous.horizon == DAY_AHEAD and previous.train_end is not None
    df = env["frame"]
    np.testing.assert_allclose(
        previous.predict(df.head(20)), env["model"].predict(df.head(20)), rtol=1e-6
    )
    champion = registry.load_version(engine, mv.version, cache_dir=tmp_path)
    assert champion.alias == registry.CHAMPION_ALIAS
    assert registry.load_champion(engine, cache_dir=tmp_path).version == champion.version

    with pytest.raises(LookupError, match="not exported in the database"):
        registry.load_version(engine, "9999", cache_dir=tmp_path)

    from sqlalchemy import update

    where = (db.ModelArtifact.name == previous.name, db.ModelArtifact.version == old)
    good = db.get_model_artifact(engine, previous.name, old)["bundle_sha256"]
    with engine.begin() as conn:
        conn.execute(update(db.ModelArtifact).where(*where).values(bundle_sha256="0" * 64))
    with pytest.raises(registry.CorruptBundleError, match="corrupt"):
        registry.load_version(engine, old, cache_dir=tmp_path)
    with engine.begin() as conn:  # restore
        conn.execute(update(db.ModelArtifact).where(*where).values(bundle_sha256=good))


def test_an_export_with_an_unknown_horizon_is_refused_and_the_others_load(env, tmp_path) -> None:
    """It used to count as day_ahead, so the model would have forecast the wrong hours."""
    from sqlalchemy import delete

    engine = env["engine"]
    champion = registry.champion_record(engine)
    row = {**champion, "version": "9001", "horizon": "weekly", "is_champion": False}
    db.store_model_artifact(engine, **row)
    with pytest.raises(LookupError, match=r"v9001: unknown horizon 'weekly' \(known: day_ahead,"):
        registry.load_version(engine, "9001", cache_dir=tmp_path)
    loaded = registry.load_champion(engine, cache_dir=tmp_path)
    assert loaded.version == champion["version"] and loaded.horizon == DAY_AHEAD
    with engine.begin() as conn:  # restore
        conn.execute(delete(db.ModelArtifact).where(db.ModelArtifact.version == "9001"))


@pytest.mark.parametrize("tag", [None, "weekly"])
def test_promote_refuses_a_version_without_a_known_horizon(env, tag) -> None:
    import mlflow

    engine, name = env["engine"], registry.REGISTERED_MODEL_NAME
    before, alias_before = registry.champion_record(engine)["version"], alias_version()
    mv = registry.register_run_model(env["run_id"])
    if tag is None:
        mlflow.MlflowClient().delete_model_version_tag(name, mv.version, "horizon")
    else:
        mlflow.MlflowClient().set_model_version_tag(name, mv.version, "horizon", tag)
    with pytest.raises(LookupError, match=f"unknown horizon {tag!r}"):
        registry.promote(mv.version, engine=engine)
    assert db.get_model_artifact(engine, name, str(mv.version)) is None  # not exported
    assert registry.champion_record(engine)["version"] == before and alias_version() == alias_before


def test_the_cache_never_serves_another_registrys_version(env, tmp_path) -> None:
    """Version numbers repeat across databases; the cached folder must match the bundle."""
    engine = env["engine"]
    row = registry.champion_record(engine)
    folder = tmp_path / row["name"] / f"v{row['version']}"

    # A folder left by another database's version of the same number: no marker, junk inside.
    folder.mkdir(parents=True)
    (folder / "MLmodel").write_text("not this model", encoding="utf-8")
    (folder / "stale.txt").write_text("x", encoding="utf-8")
    champ = registry.load_champion(engine, cache_dir=tmp_path)
    assert not (folder / "stale.txt").exists()  # rebuilt from the database's bundle
    assert (folder / registry.CACHE_MARKER).read_text(encoding="utf-8") == row["bundle_sha256"]
    df = env["frame"]
    np.testing.assert_allclose(
        champ.predict(df.head(5)), env["model"].predict(df.head(5)), rtol=1e-6
    )

    # A marker naming another bundle: rebuilt as well. The right marker: reused as is.
    (folder / registry.CACHE_MARKER).write_text("f" * 64, encoding="utf-8")
    (folder / "stale.txt").write_text("x", encoding="utf-8")
    registry.load_champion(engine, cache_dir=tmp_path)
    assert not (folder / "stale.txt").exists()
    (folder / "kept.txt").write_text("x", encoding="utf-8")
    registry.load_champion(engine, cache_dir=tmp_path)
    assert (folder / "kept.txt").exists()  # cache hit: nothing unpacked again


def test_version_tags_carry_cv_metrics(env) -> None:
    import mlflow

    tags = (
        mlflow.MlflowClient()
        .get_model_version(registry.REGISTERED_MODEL_NAME, alias_version())
        .tags
    )
    assert tags["horizon"] == "day_ahead" and tags["model"] == "lightgbm"
    assert "lightgbm_mae_mean" in tags and "beats_all_baselines" in tags


def test_promote_moves_both_pointers_rollback(env) -> None:
    engine = env["engine"]
    v1 = alias_version()
    mv2 = registry.register_run_model(env["run_id"])  # a newer version, same run
    assert int(mv2.version) > int(v1)

    registry.promote(mv2.version, engine=engine)
    assert alias_version() == mv2.version
    assert registry.champion_record(engine)["version"] == str(mv2.version)
    listing = db.list_model_artifacts(engine, registry.REGISTERED_MODEL_NAME)
    assert listing["is_champion"].sum() == 1 and str(mv2.version) in set(listing["version"])

    registry.promote(v1, engine=engine)  # rollback = one call, both pointers move
    assert alias_version() == v1
    assert registry.champion_record(engine)["version"] == str(v1)
    assert registry.load_champion(engine, cache_dir=env["cache"]).version == str(v1)


def test_promote_failing_mlflow_alias_leaves_the_db_champion_unchanged(env, monkeypatch) -> None:
    import mlflow

    engine = env["engine"]
    before = registry.champion_record(engine)["version"]
    alias_before = alias_version()
    mv = registry.register_run_model(env["run_id"])

    def boom(self, *a, **k):
        raise RuntimeError("mlflow unreachable")

    with monkeypatch.context() as m, pytest.raises(RuntimeError, match="mlflow unreachable"):
        m.setattr(mlflow.MlflowClient, "set_registered_model_alias", boom)
        registry.promote(mv.version, engine=engine)
    assert registry.champion_record(engine)["version"] == before  # serving untouched
    assert alias_version() == alias_before


def test_promote_failing_db_pointer_restores_the_mlflow_alias(env, monkeypatch) -> None:
    engine = env["engine"]
    before = registry.champion_record(engine)["version"]
    alias_before = alias_version()
    mv = registry.register_run_model(env["run_id"])

    def boom(*a, **k):
        raise RuntimeError("db down")

    with monkeypatch.context() as m, pytest.raises(RuntimeError, match="db down"):
        m.setattr(db, "set_champion", boom)
        registry.promote(mv.version, engine=engine)
    assert alias_version() == alias_before != mv.version  # alias put back
    assert registry.champion_record(engine)["version"] == before


def test_promote_alias_lookup_error_is_not_mistaken_for_no_alias(env, monkeypatch) -> None:
    """A transient MLflow error reading the alias must stop the promotion before anything moves."""
    import mlflow
    from mlflow.exceptions import MlflowException
    from mlflow.protos.databricks_pb2 import TEMPORARILY_UNAVAILABLE

    engine = env["engine"]
    before = registry.champion_record(engine)["version"]
    alias_before = alias_version()
    mv = registry.register_run_model(env["run_id"])
    moved: list[tuple] = []

    def flaky(self, *a, **k):
        raise MlflowException("backend hiccup", error_code=TEMPORARILY_UNAVAILABLE)

    with monkeypatch.context() as m, pytest.raises(MlflowException, match="backend hiccup"):
        m.setattr(mlflow.MlflowClient, "get_registered_model", flaky)
        m.setattr(mlflow.MlflowClient, "set_registered_model_alias", lambda s, *a: moved.append(a))
        m.setattr(
            mlflow.MlflowClient, "delete_registered_model_alias", lambda s, *a: moved.append(a)
        )
        registry.promote(mv.version, engine=engine)
    assert moved == []  # neither alias call ran
    assert alias_version() == alias_before
    assert registry.champion_record(engine)["version"] == before


def test_first_promotion_failing_db_pointer_removes_the_new_alias(env, monkeypatch) -> None:
    import mlflow

    engine = env["engine"]
    name = "first-promotion-model"
    mv = registry.register_run_model(env["run_id"], name=name)
    assert mlflow.MlflowClient().get_registered_model(name).aliases == {}  # no alias yet

    def boom(*a, **k):
        raise RuntimeError("db down")

    with monkeypatch.context() as m, pytest.raises(RuntimeError, match="db down"):
        m.setattr(db, "set_champion", boom)
        registry.promote(mv.version, engine=engine, name=name)
    assert mlflow.MlflowClient().get_registered_model(name).aliases == {}  # alias removed
    assert registry.champion_record(engine, name=name) is None


def test_failed_alias_restore_logs_and_raises_the_original_db_error(
    env, monkeypatch, caplog
) -> None:
    import mlflow

    engine = env["engine"]
    before = registry.champion_record(engine)["version"]
    alias_before = alias_version()
    mv = registry.register_run_model(env["run_id"])
    original = mlflow.MlflowClient.set_registered_model_alias
    calls: list[str] = []

    def move_then_fail(self, name, alias, version):
        calls.append(str(version))
        if len(calls) > 1:  # the restore
            raise RuntimeError("mlflow unreachable")
        return original(self, name, alias, version)

    def boom(*a, **k):
        raise RuntimeError("db down")

    with monkeypatch.context() as m, pytest.raises(RuntimeError, match="db down"):
        m.setattr(db, "set_champion", boom)
        m.setattr(mlflow.MlflowClient, "set_registered_model_alias", move_then_fail)
        caplog.set_level("ERROR", logger=registry.log.name)
        registry.promote(mv.version, engine=engine)
    assert calls == [str(mv.version), str(alias_before)]  # moved, then tried to restore
    (record,) = [r for r in caplog.records if "disagree" in r.getMessage()]
    assert str(mv.version) in record.getMessage() and str(alias_before) in record.getMessage()
    assert record.exc_info is not None  # logged with the restore traceback
    assert registry.champion_record(engine)["version"] == before
    original(mlflow.MlflowClient(), registry.REGISTERED_MODEL_NAME, "champion", alias_before)


def test_promote_prunes_old_exports_but_never_the_champion(env) -> None:
    engine = env["engine"]
    champ = registry.champion_record(engine)["version"]
    for _ in range(3):
        mv = registry.register_run_model(env["run_id"])
        registry.promote(mv.version, engine=engine, keep_versions=2)
    listing = db.list_model_artifacts(engine, registry.REGISTERED_MODEL_NAME)
    assert len(listing) == 2
    assert listing["is_champion"].sum() == 1 and str(mv.version) in set(listing["version"])
    registry.promote(champ, engine=engine, keep_versions=2)  # old champion re-exported on demand
    assert registry.champion_record(engine)["version"] == str(champ)


def test_latest_training_run_id(env) -> None:
    assert registry.latest_training_run_id() == env["run_id"]
    with pytest.raises(LookupError, match="no training runs"):
        registry.latest_training_run_id(experiment="empty-experiment")


def test_cli(env, capsys) -> None:
    url = env["db_url"]
    assert registry.main(["--show", "--database-url", url]) == 0
    assert "@champion = v" in capsys.readouterr().out
    before = int(alias_version())
    assert registry.main(["--promote-latest", "--database-url", url]) == 0
    assert int(alias_version()) > before
    assert registry.main(["--promote", str(before), "--database-url", url]) == 0
    assert int(alias_version()) == before
    assert registry.champion_record(env["engine"])["version"] == str(before)
    assert registry.main(["--show", "--name", "unknown-model", "--database-url", url]) == 0
    assert "no champion" in capsys.readouterr().out
