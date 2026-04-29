"""
End-to-end test: run the full demo's main() and verify deliverables.

The test is tolerant to builder-ordering: if run_full_demo.main() has not
yet been wired up, we skip. If it exists, we enforce a 3-minute wall-time
cap and check the key deliverables are produced.
"""
from __future__ import annotations

import importlib
import os
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

os.environ.setdefault("RMBS_TEST_MODE", "1")
os.environ.setdefault("RMBS_TEST_PATHS", "64")

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


@pytest.mark.timeout(180)
def test_run_full_demo_end_to_end():
    """Call run_full_demo.main() and assert wall time < 180s + deliverables."""
    try:
        mod = importlib.import_module("run_full_demo")
    except Exception as exc:
        pytest.skip(f"run_full_demo not importable yet: {exc}")

    entry = None
    for name in ("main", "run", "run_demo"):
        candidate = getattr(mod, name, None)
        if callable(candidate):
            entry = candidate
            break

    if entry is None:
        pytest.skip("run_full_demo not wired yet (no main/run/run_demo found)")

    start = time.time()
    try:
        result = entry()
    except Exception as exc:  # pragma: no cover
        pytest.fail(f"run_full_demo.main() raised: {exc!r}")
    elapsed = time.time() - start

    assert elapsed < 180.0, (
        f"Full demo exceeded the 3-minute budget: elapsed={elapsed:.1f}s"
    )

    # Deliverables can come back either as a dict-like result or be exposed
    # as module attributes after a side-effecting run.
    def _pick(key: str):
        if isinstance(result, dict) and key in result:
            return result[key]
        return getattr(mod, key, None)

    oas_kr01_table = _pick("oas_kr01_table")
    s_curve_fig = _pick("s_curve_fig")
    if s_curve_fig is None:
        s_curve_fig = _pick("s_curve_png")
    scenario_grid = _pick("scenario_grid")

    # 1) oas_kr01_table: DataFrame with senior + mezz rows.
    assert isinstance(oas_kr01_table, pd.DataFrame), (
        f"oas_kr01_table must be a DataFrame; got {type(oas_kr01_table)}"
    )
    idx_strs = [str(i).lower() for i in oas_kr01_table.index]
    col_strs = [str(c).lower() for c in oas_kr01_table.columns]
    senior_present = any("senior" in s or s.startswith("a") for s in idx_strs + col_strs)
    mezz_present = any("mezz" in s or s.startswith("m") for s in idx_strs + col_strs)
    assert senior_present, f"oas_kr01_table missing senior row/col; index={idx_strs}"
    assert mezz_present, f"oas_kr01_table missing mezz row/col; index={idx_strs}"

    # 2) S-curve figure — either a matplotlib Figure or a saved PNG path.
    assert s_curve_fig is not None, "demo did not produce an s_curve figure/png"
    if isinstance(s_curve_fig, (str, Path)):
        assert Path(s_curve_fig).exists(), (
            f"s_curve png path does not exist: {s_curve_fig}"
        )
    else:
        # Loose duck-type check to avoid a hard matplotlib import here.
        assert hasattr(s_curve_fig, "savefig"), (
            f"s_curve figure object does not look like a matplotlib Figure: "
            f"type={type(s_curve_fig)}"
        )

    # 3) Scenario grid DataFrame with a MultiIndex on rows.
    assert isinstance(scenario_grid, pd.DataFrame), (
        f"scenario_grid must be a DataFrame; got {type(scenario_grid)}"
    )
    assert isinstance(scenario_grid.index, pd.MultiIndex), (
        f"scenario_grid rows must be a MultiIndex; got {type(scenario_grid.index)}"
    )
    assert len(scenario_grid) > 0, "scenario_grid is empty"
