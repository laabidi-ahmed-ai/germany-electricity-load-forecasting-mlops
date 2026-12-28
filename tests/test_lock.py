"""The lock file (requirements/constraints.txt) must match what the project declares, and the
other files with exact versions must match the lock.

Every job installs with `-c requirements/constraints.txt`, so a dependency added to
pyproject.toml without re-running `make lock`, or a bound changed so that the pinned
version no longer satisfies it, would make the jobs install something untested (or fail
to install). The Docker image installs requirements/runtime.txt and the public dashboard
dashboard/requirements.txt. These checks are offline: they read the files, they do not
resolve anything.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

from config.settings import PROJECT_ROOT

LOCK = PROJECT_ROOT / "requirements" / "constraints.txt"
RUNTIME_LOCK = PROJECT_ROOT / "requirements" / "runtime.txt"  # the Docker image's
DASHBOARD = PROJECT_ROOT / "dashboard" / "requirements.txt"  # the public dashboard's
PROJECT = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def entries(path: Path) -> list[str]:
    """The packages of a requirements or lock file, without comments and options (``-c``)."""
    lines = (raw.split("#", 1)[0].strip() for raw in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("-")]


def locked_versions(path: Path = LOCK) -> dict[str, list[Version]]:
    """Package -> pinned version(s); a package may have one pin per Python version."""
    pins: dict[str, list[Version]] = {}
    for line in entries(path):
        spec = line.split(";", 1)[0].strip()
        assert "==" in spec, f"not an exact pin: {line!r}"
        name, version = spec.split("==", 1)
        pins.setdefault(canonicalize_name(name), []).append(Version(version.strip()))
    return pins


def declared() -> list[str]:
    reqs = list(PROJECT["dependencies"])
    for extra in PROJECT["optional-dependencies"].values():
        reqs.extend(extra)
    reqs.extend(entries(PROJECT_ROOT / "requirements" / "ingest.txt"))
    return reqs


@pytest.mark.parametrize("path", [LOCK, RUNTIME_LOCK], ids=lambda p: p.name)
def test_lock_contains_only_exact_pins(path: Path) -> None:
    assert locked_versions(path)  # parses, and every entry is `name==version`


@pytest.mark.parametrize("requirement", declared())
def test_every_declared_dependency_is_locked_within_its_bounds(requirement: str) -> None:
    req = Requirement(requirement)
    pins = locked_versions().get(canonicalize_name(req.name))
    assert pins, f"{req.name} is declared but not in the lock file - run `make lock`"
    for version in pins:
        assert req.specifier.contains(version, prereleases=True), (
            f"locked {req.name}=={version} violates '{requirement}' - run `make lock`"
        )


def test_the_image_gets_the_locked_versions_without_the_development_tools() -> None:
    """runtime.txt is constraints.txt minus what only the ``dev`` extra needs."""
    assert set(entries(RUNTIME_LOCK)) < set(entries(LOCK))  # same versions, same markers
    in_the_image = set(locked_versions(RUNTIME_LOCK))
    assert not in_the_image & {"pytest", "pytest-cov", "ruff"}
    needed = {canonicalize_name(Requirement(r).name) for r in PROJECT["dependencies"]}
    assert needed <= in_the_image


def test_make_lock_and_lock_upgrade_write_both_files() -> None:
    """In this order: the second command takes its versions from the first one's file."""
    makefile = (PROJECT_ROOT / "Makefile").read_text(encoding="utf-8")
    for target, option in (("lock", ""), ("lock-upgrade", " --upgrade")):
        recipe = re.search(rf"^{target}:.*\n((?:\t.*\n)+)", makefile, flags=re.MULTILINE)
        assert recipe is not None
        assert recipe[1].split("\n")[:-1] == [f"\t$(LOCK_CMD){option}", "\t$(RUNTIME_LOCK_CMD)"]


@pytest.mark.parametrize("requirement", entries(DASHBOARD))
def test_the_dashboard_has_the_locked_versions(requirement: str) -> None:
    """Streamlit Cloud installs dashboard/requirements.txt, not the lock."""
    req = Requirement(requirement)
    (locked,) = locked_versions()[canonicalize_name(req.name)]
    assert str(req.specifier) == f"=={locked}", (
        f"dashboard/requirements.txt has '{requirement}', the lock {locked} - copy that version"
    )


def test_the_dashboard_locks_what_its_packages_install_in_turn() -> None:
    """The ``-c`` line, with a path that pip and uv read relative to the file it is in."""
    lines = [line.strip() for line in DASHBOARD.read_text(encoding="utf-8").splitlines()]
    options = [line.split() for line in lines if line.startswith("-")]
    assert options == [["-c", "../requirements/constraints.txt"]]
    assert (DASHBOARD.parent / options[0][1]).resolve() == LOCK.resolve()


def test_lock_keeps_the_known_breaking_majors_out() -> None:
    """The two caps from the October incidents (docs/engineering-log.md §2) hold in the lock too."""
    pins = locked_versions()
    assert all(v < Version("3") for v in pins["pandas"])
    assert all(v < Version("2.5") for v in pins["numpy"])
