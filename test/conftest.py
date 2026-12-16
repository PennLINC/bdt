"""Fixtures shared by all of BDT's tests."""

import pytest


@pytest.fixture(autouse=True)
def _run_in_tmp_path(tmp_path, monkeypatch):
    """Run every test in its own empty directory.

    Nipype interfaces that are run directly write their outputs to the current directory.
    Without this, those files land in the checkout,
    and tests running in parallel overwrite each other's outputs.
    """
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def _no_version_checks(monkeypatch):
    """Keep the command-line interface from contacting the network for version checks."""
    from bdt.cli import version

    monkeypatch.setattr(version, 'check_latest', lambda: None)
    monkeypatch.setattr(version, 'is_flagged', lambda: (False, None))
