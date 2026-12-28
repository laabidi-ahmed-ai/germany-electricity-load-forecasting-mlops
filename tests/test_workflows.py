"""GitHub Actions workflow contracts (offline): structure, secrets, inputs, schedules, lean ingest."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import yaml
from sqlalchemy.engine import make_url

from config.settings import PROJECT_ROOT

WORKFLOWS = PROJECT_ROOT / ".github" / "workflows"
ACTIONS = PROJECT_ROOT / ".github" / "actions"
SETUP_ACTION = "./.github/actions/setup"
SCHEDULED = {"ingest.yml", "forecast.yml", "monitor_retrain.yml"}
HEAVY_MODULES = (
    "alembic",  # migrations run by hand; the lean ingest install does not have it
    "lightgbm",
    "mlflow",
    "evidently",
    "sklearn",
    "scipy",
    "torch",
    "streamlit",
    "fastapi",
    "optuna",
)


def load(name: str) -> dict:
    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    # PyYAML parses the bare key `on` as boolean True.
    data["on"] = data.pop(True, data.get("on"))
    return data


def steps(wf: dict) -> list[dict]:
    (job,) = wf["jobs"].values()
    return job["steps"]


def run_lines(wf: dict) -> str:
    return "\n".join(s.get("run", "") for s in steps(wf))


def setup_step(wf: dict) -> dict:
    """The shared setup step (secret check, Python, dependencies) every DB job uses."""
    return next(s for s in steps(wf) if s.get("uses") == SETUP_ACTION)


def scripts(path: Path) -> list[tuple[str, str]]:
    """(step name, script) of every ``run:`` block in a workflow or a local action."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    step_lists = [job.get("steps", []) for job in data.get("jobs", {}).values()]  # a workflow
    step_lists.append(data.get("runs", {}).get("steps", []))  # an action
    return [
        (step.get("name", f"step {n}"), step["run"])
        for step_list in step_lists
        for n, step in enumerate(step_list, start=1)
        if "run" in step
    ]


@pytest.mark.parametrize("name", sorted(SCHEDULED | {"bootstrap.yml", "ci.yml"}))
def test_workflow_parses_and_has_a_single_job_with_timeout(name: str) -> None:
    wf = load(name)
    assert "jobs" in wf and len(wf["jobs"]) == 1
    (job,) = wf["jobs"].values()
    assert job["runs-on"] == "ubuntu-24.04"  # pinned, so image upgrades are deliberate
    assert job["timeout-minutes"] > 0
    assert any(s.get("uses", "").startswith("actions/checkout@") for s in job["steps"])
    assert any(  # directly (CI) or through the shared setup action (the DB jobs)
        s.get("uses", "").startswith("actions/setup-python@") or s.get("uses") == SETUP_ACTION
        for s in job["steps"]
    )


@pytest.mark.parametrize("name", sorted(SCHEDULED))
def test_scheduled_workflows_have_cron_and_manual_dispatch(name: str) -> None:
    on = load(name)["on"]
    assert "workflow_dispatch" in on
    crons = [s["cron"] for s in on["schedule"]]
    assert len(crons) == 1 and len(crons[0].split()) == 5


def test_bootstrap_is_manual_only() -> None:
    on = load("bootstrap.yml")["on"]
    assert list(on) == ["workflow_dispatch"]
    inputs = on["workflow_dispatch"]["inputs"]
    assert {"start", "skip_backfill", "skip_training", "horizon", "promote"} <= set(inputs)
    assert inputs["horizon"]["options"] == ["day_ahead", "d_plus_1"]
    # the champion's horizon: a default run must not silently train the old task
    assert inputs["horizon"]["default"] == "d_plus_1" and inputs["promote"]["default"] is True


def test_bootstrap_can_evaluate_a_horizon_without_touching_production() -> None:
    """promote=false trains + backtests only: no registration, no forecast, no monitoring event."""
    by_name = {s.get("name", ""): s for s in steps(load("bootstrap.yml"))}
    train_step = next(s for n, s in by_name.items() if n.startswith("Train"))
    assert '--horizon "$HORIZON"' in train_step["run"]
    backtest = next(s for n, s in by_name.items() if n.startswith("Out-of-sample backtest"))
    assert "!inputs.promote" in backtest["if"] and '--horizon "$HORIZON"' in backtest["run"]
    # the champion's horizon gets the fair backtest (issue-time weather, src.monitoring.fair_backtest)
    assert 'if [ "$HORIZON" = "d_plus_1" ]; then FLAGS="--fair-weather"; fi' in backtest["run"]
    assert backtest["run"].rstrip().endswith("$FLAGS")
    for prefix in ("Register", "First forecast", "Monitoring check"):
        step = next(s for n, s in by_name.items() if n.startswith(prefix))
        assert "inputs.promote" in step["if"] and "!inputs.promote" not in step["if"]


def test_promoting_workflows_share_one_concurrency_group() -> None:
    """bootstrap (every run, even evaluate-only) and monitor-retrain must never overlap:
    --promote-latest could otherwise promote a concurrent evaluate-only model."""
    for name in ("bootstrap.yml", "monitor_retrain.yml"):
        assert load(name)["concurrency"] == {"group": "promotion", "cancel-in-progress": False}
    others = {load(n)["concurrency"]["group"] for n in ("ingest.yml", "forecast.yml", "ci.yml")}
    assert not any("promotion" in g for g in others)


@pytest.mark.parametrize("name", sorted(SCHEDULED | {"bootstrap.yml"}))
def test_jobs_use_secrets_and_never_hardcode_them(name: str) -> None:
    wf = load(name)
    (job,) = wf["jobs"].values()
    env = job["env"]
    assert env["DATABASE_URL"] == "${{ secrets.DATABASE_URL }}"
    text = (WORKFLOWS / name).read_text(encoding="utf-8")
    assert "postgresql://" not in text and "postgres://" not in text  # no inline URLs
    names = [s.get("uses", s.get("name")) for s in steps(wf)]
    assert names.index(SETUP_ACTION) == 1  # right after the checkout
    assert job.get("permissions", wf.get("permissions")) == {"contents": "read"}


def test_no_script_contains_an_expression() -> None:
    """GitHub fills in ``${{ }}`` before the shell reads a script, so a value belongs in
    ``env:``, where it stays data. ``if:``, ``env:`` and ``with:`` involve no shell."""
    files = [*WORKFLOWS.iterdir(), *ACTIONS.rglob("action.*")]
    files = sorted(p for p in files if p.suffix in {".yml", ".yaml"})
    # the search found the files it is meant to check
    assert {p.name for p in files} >= SCHEDULED | {"bootstrap.yml", "ci.yml", "action.yml"}
    found = [
        f"{path.relative_to(PROJECT_ROOT).as_posix()}: step '{step}'"
        for path in files
        for step, script in scripts(path)
        if "${{" in script
    ]
    assert not found, "pass these values through `env:` instead:\n" + "\n".join(found)


@pytest.mark.parametrize(
    ("name", "command", "var", "value"),
    [
        ("bootstrap.yml", "src.data.ingest --backfill", "START", "${{ inputs.start }}"),
        ("bootstrap.yml", "src.models.train", "HORIZON", "${{ inputs.horizon }}"),
        ("bootstrap.yml", "--backtest-days 365", "HORIZON", "${{ inputs.horizon }}"),
        ("ingest.yml", "--gap-scan daily", "SOURCES", "${{ inputs.sources || 'smard,weather' }}"),
        ("ingest.yml", "--backfill", "SOURCES", "${{ inputs.sources }}"),
        ("ingest.yml", "--backfill", "START", "${{ inputs.start }}"),
        ("forecast.yml", "src.serving.batch_forecast", "HOURS", "${{ inputs.hours || '24' }}"),
        ("forecast.yml", "src.serving.batch_forecast", "FORCE", "${{ inputs.force }}"),
        ("monitor_retrain.yml", "src.monitoring.retrain", "MODE", "${{ inputs.mode || 'auto' }}"),
        ("monitor_retrain.yml", "src.monitoring.retrain", "DRY_RUN", "${{ inputs.dry_run }}"),
    ],
)
def test_inputs_reach_the_scripts_as_quoted_variables(
    name: str, command: str, var: str, value: str
) -> None:
    """A scheduled run has no inputs, so the defaults it needs are in the ``env:`` values."""
    step = next(s for s in steps(load(name)) if command in s.get("run", ""))
    assert step["env"][var] == value
    uses = step["run"].count(f"${var}")
    assert uses > 0 and uses == step["run"].count(f'"${var}"')  # always in double quotes


@pytest.mark.parametrize("name", sorted(SCHEDULED))
def test_scheduled_jobs_pass_the_optional_datadog_key(name: str) -> None:
    (job,) = load(name)["jobs"].values()
    assert job["env"]["DD_API_KEY"] == "${{ secrets.DD_API_KEY }}"
    assert job["env"]["DD_SITE"] == "${{ vars.DD_SITE }}"  # a repository variable, not a secret


def test_setup_action_checks_the_secret_and_installs_lean_or_full() -> None:
    action = yaml.safe_load(
        (PROJECT_ROOT / ".github" / "actions" / "setup" / "action.yml").read_text(encoding="utf-8")
    )
    assert action["runs"]["using"] == "composite"
    assert action["inputs"]["requirements"]["default"] == ""
    action_steps = action["runs"]["steps"]
    assert "DATABASE_URL secret is not set" in action_steps[0]["run"]
    python = next(s for s in action_steps if s.get("uses", "").startswith("actions/setup-python@"))
    assert python["with"]["python-version"] == "3.11"
    assert "inputs.requirements" in python["with"]["cache-dependency-path"]  # lean jobs cache lean
    assert "requirements/constraints.txt" in python["with"]["cache-dependency-path"]
    install = action_steps[-1]["run"]
    # both the lean and the full install are pinned by the lock file
    assert 'pip install -r "$REQUIREMENTS" -c requirements/constraints.txt' in install
    assert "pip install . -c requirements/constraints.txt" in install


def test_ci_and_docker_install_the_locked_versions() -> None:
    ci = run_lines(load("ci.yml"))
    assert 'pip install -e ".[dev]" -c requirements/constraints.txt' in ci
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    # the lock without the development tools (tests/test_lock.py compares it with the full one)
    lock_copy = dockerfile.index("COPY requirements/runtime.txt")
    lock_install = dockerfile.index("pip install -r requirements/runtime.txt")
    # the dependency layer is built before any source is copied, so edits keep it cached
    assert lock_copy < lock_install < dockerfile.index("COPY src")
    assert lock_install < dockerfile.index("COPY pyproject.toml")
    assert "pip install --no-deps ." in dockerfile


def test_ci_runs_the_migrations_on_postgres_and_accepts_no_skipped_test() -> None:
    """Production is Postgres, and pytest stays green when it skips the tests that need one."""
    (job,) = load("ci.yml")["jobs"].values()
    service = job["services"]["postgres"]
    # one fixed version of TimescaleDB and of Postgres, never `latest`
    assert re.fullmatch(r"timescale/timescaledb:\d+\.\d+\.\d+-pg\d+", service["image"])
    # over TCP: on its socket the image already answers before it restarts
    assert "pg_isready -h 127.0.0.1" in service["options"]

    step = next(s for s in job["steps"] if "pytest -m integration" in s.get("run", ""))
    assert "if" not in step and "continue-on-error" not in step
    url = make_url(step["env"]["TEST_POSTGRES_URL"])
    assert url.host == "localhost" and service["ports"] == [f"{url.port}:5432"]
    assert url.password == service["env"]["POSTGRES_PASSWORD"]
    assert "tests/test_migrations.py --junitxml=" in step["run"]
    # the step's last command: all tests are in the report and none was skipped, or it fails
    rule = step["run"].split("grep ", 1)[1]
    expected = re.search(r"""'skipped="0" tests="(\d+)"'""", rule)
    assert expected and int(expected[1]) >= 7 and "exit 1" in rule


def test_ci_fails_below_90_percent_coverage_and_shows_the_total() -> None:
    wf = load("ci.yml")
    step = next(s for s in steps(wf) if 'pytest -m "not integration"' in s.get("run", ""))
    assert "if" not in step and "continue-on-error" not in step
    assert "--cov=src --cov=dashboard --cov=config --cov-branch" in step["run"]
    limit = re.search(r"--cov-fail-under=(\d+)", step["run"])
    assert limit and int(limit[1]) >= 90
    assert "--cov-precision=2" in step["run"]  # else 89.5 % is rounded to 90 and passes
    summary = next(s for s in steps(wf) if "$GITHUB_STEP_SUMMARY" in s.get("run", ""))
    assert "coverage report --format=total" in summary["run"]


def test_ci_can_only_read_the_repository() -> None:
    wf = load("ci.yml")
    (job,) = wf["jobs"].values()
    assert job.get("permissions", wf.get("permissions")) == {"contents": "read"}


def test_actions_run_on_node_24() -> None:
    """checkout v4 / setup-python v5 run on the deprecated Node 20 runtime."""
    texts = [p.read_text(encoding="utf-8") for p in WORKFLOWS.glob("*.yml")]
    texts.append((PROJECT_ROOT / ".github" / "actions" / "setup" / "action.yml").read_text())
    for text in texts:
        assert "actions/checkout@v4" not in text and "actions/setup-python@v5" not in text


def test_schedule_order_ingest_then_forecast_then_monitor() -> None:
    def cron(name: str) -> list[str]:
        return load(name)["on"]["schedule"][0]["cron"].split()

    ingest, forecast, monitor = (
        cron("ingest.yml"),
        cron("forecast.yml"),
        cron("monitor_retrain.yml"),
    )
    assert ingest[1] == "*" and forecast[1] != "*" and monitor[1] != "*"  # hourly vs daily
    # the daily jobs run after that hour's ingest, and the monitor after the forecast
    assert int(ingest[0]) < int(forecast[0])
    assert (int(forecast[1]), int(forecast[0])) < (int(monitor[1]), int(monitor[0]))


def test_the_fair_backtest_issue_is_not_later_than_the_forecast_schedule() -> None:
    """The fair backtest replays each D+1 issue at ISSUE_TIME_UTC. If the forecast moved
    earlier without it, the replay would read weather forecasts the live job did not have."""
    from src.monitoring.fair_backtest import ISSUE_TIME_UTC

    minute, hour, *rest = load("forecast.yml")["on"]["schedule"][0]["cron"].split()
    assert rest == ["*", "*", "*"]  # daily
    scheduled = timedelta(hours=int(hour), minutes=int(minute))
    assert scheduled >= ISSUE_TIME_UTC


@pytest.mark.parametrize("name", ["forecast.yml", "monitor_retrain.yml"])
def test_backup_crons_are_not_earlier_than_the_start_of_the_day(name: str) -> None:
    """The once-per-day guard would count an earlier run for the day before and skip it."""
    from src.data.db import DAY_START_UTC

    minute, hour, *_ = load(name)["on"]["schedule"][0]["cron"].split()
    assert timedelta(hours=int(hour), minutes=int(minute)) >= DAY_START_UTC


def test_daily_jobs_run_once_per_day_and_monitor_follows_the_forecast() -> None:
    """GitHub's cron is only a backup (it ran 5-8 h late); a late backup must not re-issue."""
    fc = load("forecast.yml")
    assert fc["name"] == "forecast"  # workflow_run below matches on this name
    assert fc["on"]["workflow_dispatch"]["inputs"]["force"]["type"] == "boolean"
    fc_text = run_lines(fc)
    assert 'FLAGS="--once-per-day"' in fc_text
    assert 'if [ "$FORCE" = "true" ]; then FLAGS=""; fi' in fc_text
    assert fc_text.rstrip().endswith("$FLAGS")

    mon = load("monitor_retrain.yml")
    assert mon["on"]["workflow_run"] == {"workflows": ["forecast"], "types": ["completed"]}
    mon_text = run_lines(mon)
    assert "--once-per-day" in mon_text
    assert '"$GITHUB_EVENT_NAME" != "workflow_dispatch"' in mon_text


def test_forecast_still_runs_when_only_the_refresh_failed() -> None:
    """An Open-Meteo outage fails the refresh; the stored data may still be enough (2 Nov)."""
    wf_steps = steps(load("forecast.yml"))
    names = [s.get("name", "") for s in wf_steps]
    refresh = next(s for s in wf_steps if s.get("name", "").startswith("Refresh"))
    assert refresh["id"] == "refresh" and "src.data.ingest" in refresh["run"]
    assert "continue-on-error" not in refresh  # the job must still end red
    after = wf_steps[names.index(refresh["name"]) + 1 :]
    assert [s["name"] for s in after] == ["Show champion", "Day-ahead forecast -> database"]
    for step in after:
        # not always(): a cancelled run, or a failed setup before the refresh, must not forecast
        assert step["if"] == "${{ success() || steps.refresh.outcome == 'failure' }}"


def test_monitor_still_runs_when_only_the_refresh_failed() -> None:
    """An Open-Meteo stall failed the refresh and skipped the daily pass (#122, 15 Nov)."""
    wf_steps = steps(load("monitor_retrain.yml"))
    names = [s.get("name", "") for s in wf_steps]
    refresh = next(s for s in wf_steps if s.get("name", "").startswith("Refresh"))
    assert refresh["id"] == "refresh" and "src.data.ingest" in refresh["run"]
    assert "continue-on-error" not in refresh  # the job must still end red
    after = wf_steps[names.index(refresh["name"]) + 1 :]
    assert [s["name"] for s in after] == ["Monitor / retrain", "Champion after this run"]
    monitor, champion = after
    # not always(): a cancelled run, or a failed setup before the refresh, must not run it
    assert monitor["if"] == "${{ success() || steps.refresh.outcome == 'failure' }}"
    assert "python -m src.monitoring.retrain" in monitor["run"]
    # read-only: prints the champion whatever happened, a failed or cancelled pass included
    assert champion["if"] == "always()" and "registry --show" in champion["run"]


def test_ingest_workflow_installs_only_the_lean_requirements() -> None:
    wf = load("ingest.yml")
    text = run_lines(wf)
    assert setup_step(wf)["with"] == {"requirements": "requirements/ingest.txt"}
    assert "pip install" not in text
    (job,) = wf["jobs"].values()
    assert job["env"]["PYTHONPATH"] == "."
    # without a start date there is no --start at all, not an empty one
    assert 'python -m src.data.ingest --backfill ${START:+--start "$START"} --sources' in text
    assert "python -m src.data.ingest --gap-scan daily --sources" in text


def test_only_the_hourly_ingest_runs_the_gap_scan() -> None:
    """The forecast and monitor refreshes must not spend the scan's budget (engineering log §14)."""
    assert "--gap-scan daily" in run_lines(load("ingest.yml"))
    for name in ("forecast.yml", "monitor_retrain.yml", "bootstrap.yml"):
        assert "--gap-scan" not in run_lines(load(name)), name


def test_heavy_workflows_install_the_project_and_run_the_right_entrypoints() -> None:
    for name in ("forecast.yml", "monitor_retrain.yml", "bootstrap.yml"):
        assert "with" not in setup_step(load(name)), name  # full project install
    fc = run_lines(load("forecast.yml"))
    assert "python -m src.data.ingest" in fc and "python -m src.serving.batch_forecast" in fc

    mon = load("monitor_retrain.yml")
    text = run_lines(mon)
    assert (
        "python -m src.monitoring.retrain" in text and "--check-only" in text and "--force" in text
    )
    (job,) = mon["jobs"].values()
    assert job["env"]["MLFLOW_TRACKING_URI"] == (
        "${{ secrets.MLFLOW_TRACKING_URI || secrets.DATABASE_URL }}"
    )

    boot = run_lines(load("bootstrap.yml"))
    for cmd in (
        "src.data.ingest --backfill",
        "src.features.build_features",
        "src.models.train",
        "src.models.registry --promote-latest",
        "src.serving.batch_forecast",
        "src.monitoring.retrain --check-only",
    ):
        assert f"python -m {cmd}" in boot, cmd


def test_lean_requirements_cover_the_ingest_cli_imports() -> None:
    """Import the ingest CLI in a fresh interpreter: no heavy module may be pulled in."""
    code = (
        "import sys, json; import src.data.ingest; "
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
    heavy = [m for m in HEAVY_MODULES if m in loaded]
    assert not heavy, f"ingest CLI imports heavy modules: {heavy}"

    listed = {
        line.split(">=")[0].split("[")[0].strip().lower()
        for line in (PROJECT_ROOT / "requirements" / "ingest.txt").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert {
        "requests",
        "pandas",
        "sqlalchemy",
        "psycopg",
        "pydantic-settings",
    } <= listed
    assert not ({"lightgbm", "mlflow", "evidently", "torch"} & listed)


def test_make_setup_upgrades_pip_through_python() -> None:
    """On Windows, pip.exe cannot replace itself while it runs."""
    makefile = (PROJECT_ROOT / "Makefile").read_text(encoding="utf-8")
    assert "$(PY) -m pip install --upgrade pip" in makefile
    assert "$(PIP) install --upgrade pip" not in makefile


def test_dockerfile_and_compose_do_not_depend_on_local_mlruns() -> None:
    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    api = compose["services"]["api"]
    assert "DATABASE_URL" in api["environment"]
    assert not any("mlruns" in v for v in api.get("volumes", []))
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "libgomp1" in dockerfile and 'CMD ["uvicorn", "src.serving.api:app"' in dockerfile


def test_the_image_has_the_dashboard_theme_but_never_a_local_secret() -> None:
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    copies = [line.split()[1:-1] for line in dockerfile.splitlines() if line.startswith("COPY ")]
    sources = [source for copy in copies for source in copy]
    assert [s for s in sources if s.startswith(".")] == [".streamlit/config.toml"]  # nor "COPY ."
    assert "ADD " not in dockerfile
    ignored = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert {".env", ".streamlit/secrets.toml"} <= set(ignored)


def test_compose_runs_the_same_postgres_version_as_ci() -> None:
    """CI's is production's. Since 18, the image wants its volume above the data folder."""
    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    database = compose["services"]["db"]
    (job,) = load("ci.yml")["jobs"].values()
    major = job["services"]["postgres"]["image"].rsplit("-pg", 1)[1]
    assert database["image"] == f"postgres:{major}" and int(major) >= 18
    assert database["volumes"] == ["pgdata:/var/lib/postgresql"]


def test_compose_lets_env_override_the_database_and_checks_each_service() -> None:
    services = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))[
        "services"
    ]
    for name in ("api", "dashboard"):
        # a hard-coded value would override DATABASE_URL from .env / the shell
        url = services[name]["environment"]["DATABASE_URL"]
        assert url == "${DATABASE_URL:-postgresql+psycopg://load:load@db:5432/load}"
    # the image's healthcheck probes the API port; the dashboard needs its own
    test = " ".join(services["dashboard"]["healthcheck"]["test"])
    assert "8501/_stcore/health" in test and "8000" not in test
