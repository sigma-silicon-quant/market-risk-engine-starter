"""Shared fixtures, and the milestone gate. Every test runs offline on the synthetic fixture.

Milestone gate: tests marked ``m1`` ... ``m6`` are automatically marked ``pending`` unless that
milestone is listed in ``[tool.mre] completed_milestones`` in ``pyproject.toml``. CI runs
``pytest -m "not pending and not slow"``. Locally, ``pytest -m m2`` runs one milestone whatever
the gate says. Tests marked ``provided`` exercise code that ships implemented and always run.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from mre.engine import RiskEngine

MILESTONES = {f"m{i}" for i in range(1, 7)}


@pytest.fixture(scope="session")
def engine() -> RiskEngine:
    return RiskEngine()


def _completed() -> set[str]:
    path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    cfg = tomllib.loads(path.read_text())
    return set(cfg.get("tool", {}).get("mre", {}).get("completed_milestones", []))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    done = _completed()
    for item in items:
        if item.get_closest_marker("provided"):
            continue
        ms = {m.name for m in item.iter_markers() if m.name in MILESTONES}
        if ms and not ms <= done:
            item.add_marker(pytest.mark.pending)
