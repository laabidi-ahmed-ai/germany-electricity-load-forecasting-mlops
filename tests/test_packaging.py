"""pyproject.toml must stay buildable: the scheduled jobs build the project on every run, with the
newest setuptools."""

from __future__ import annotations

import tomllib

from packaging.requirements import Requirement

from config.settings import PROJECT_ROOT

PYPROJECT = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_the_license_has_the_format_that_new_setuptools_builds() -> None:
    """Setuptools stops supporting the old table format (``{ text = "MIT" }``) in February 2027.
    The plain name needs setuptools 77."""
    assert PYPROJECT["project"]["license"] == "MIT"
    requires = [Requirement(r) for r in PYPROJECT["build-system"]["requires"]]
    (setuptools,) = (r for r in requires if r.name == "setuptools")
    assert not setuptools.specifier.contains("76.1.0")
