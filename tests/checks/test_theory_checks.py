"""Runs every theory check in scripts/checks/ (fast `small` versions) and fails
if any asserted measurement disagrees with its formula. Full versions, with
figures: `uv run python scripts/checks/<name>.py`."""

import importlib
import pathlib
import sys

import pytest

CHECKS = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "checks"
sys.path.insert(0, str(CHECKS))

MODULES = sorted(p.stem for p in CHECKS.glob("s[0-9]*_*.py"))


def test_all_sections_have_checks():
    assert sorted(int(m.split("_")[0][1:]) for m in MODULES) == [1, 2, 3, 4, 5, 6, 11, 12, 13, 15]


@pytest.mark.parametrize("name", MODULES)
def test_check(name):
    module = importlib.import_module(name)
    results, _ = module.run(small=True)
    failed = [r for r in results if r.assert_it and not r.ok]
    assert not failed, "\n".join(f"{r.name}: measured {r.measured:.6g}, expected {r.expected:.6g}" for r in failed)
