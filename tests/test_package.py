"""Smoke tests for the copywrite package scaffold."""

import sys

import copywrite


def test_package_exposes_version() -> None:
    """Package imports cleanly and defines a non-empty version string."""
    assert isinstance(copywrite.__version__, str)
    assert copywrite.__version__.strip() != ""


def test_package_import_is_cpu_only() -> None:
    """Importing copywrite must not eagerly load GPU or ML frameworks."""
    for forbidden_module in ("torch", "diffusers", "transformers"):
        assert forbidden_module not in sys.modules
