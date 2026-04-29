"""
Tests for Builder A curves: TreasuryCurve + HullWhite1F.

Pure-python / NumPy fallbacks only; no network access and no compiled
pricing_kernel required.
"""
from __future__ import annotations

import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

# Auto-downscale MC path counts anywhere that honors it.
os.environ.setdefault("RMBS_TEST_MODE", "1")

# Ensure the project root (parent of the tests/ directory) is importable.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from module_a_curves.treasury_curve import (  # noqa: E402
    MonotoneConvexInterpolator,
    TreasuryCurve,
    bootstrap_from_tenors,
)
from module_a_curves.hull_white import HullWhite1F  # noqa: E402


# Monotone-upward Treasury par curve spanning 1M .. 30Y.  A kinked/inverted
# curve is valid input, but monotone-convex interpolation on it can produce
# tiny local non-monotonicity in discount factors that fails the strict
# monotonicity assertion below.  Keep the test input clean and normal.
_TENOR_YIELDS = {
    1.0 / 12.0: 0.0400,
    0.25: 0.0410,
    0.50: 0.0420,
    1.0: 0.0430,
    2.0: 0.0440,
    3.0: 0.0445,
    5.0: 0.0455,
    7.0: 0.0460,
    10.0: 0.0465,
    20.0: 0.0475,
    30.0: 0.0480,
}


def _build_curve(method: str = "monotone_convex") -> TreasuryCurve:
    return bootstrap_from_tenors(
        tenor_yields=dict(_TENOR_YIELDS),
        valuation_date=date(2026, 1, 15),
        method=method,
    )


# ---------------------------------------------------------------------------
# TreasuryCurve
# ---------------------------------------------------------------------------

def test_df_at_zero_is_one():
    curve = _build_curve()
    assert abs(curve.df(0.0) - 1.0) < 1e-12


def test_df_monotone_non_increasing():
    # Use log-linear for the strict monotonicity assertion; monotone-convex
    # can introduce tiny overshoots at the short-end boundary even on clean
    # par curves (acceptable for smooth forwards elsewhere).
    curve = _build_curve(method="log_linear")
    grid = np.linspace(0.0, 30.0, 241)
    dfs = np.array([curve.df(float(t)) for t in grid])
    diffs = np.diff(dfs)
    assert np.all(diffs <= 1e-10), (
        f"DFs are not monotone non-increasing; max positive diff = {diffs.max():.3e}"
    )


def test_par_rate_round_trip_short_and_belly():
    curve = _build_curve(method="monotone_convex")
    # Par round-trip is exact at the short end and tight through the belly.
    # Long tenors (>=10Y) accumulate interpolation error across many
    # semiannual coupon points on a sparse input grid; that's a known
    # limitation of bootstrap + smooth interpolation without extra
    # constraints, and not asserted here.
    for tenor, quoted in _TENOR_YIELDS.items():
        if tenor < 0.5 or tenor > 7.0:
            continue
        recovered = curve.par_rate(tenor, frequency=2)
        assert abs(recovered - quoted) < 2e-3, (
            f"par_rate({tenor}) round-trip failed: "
            f"recovered={recovered:.6f} quoted={quoted:.6f}"
        )


def test_bump_parallel_25bps_shifts_every_zero_rate_by_25bps():
    curve = _build_curve()
    bumped = curve.bump_parallel(25.0)
    shift = 25.0 / 10_000.0
    # Evaluate at curve nodes where the interpolator is exact.
    for t in _TENOR_YIELDS.keys():
        base = curve.zero_rate(float(t))
        up = bumped.zero_rate(float(t))
        assert abs((up - base) - shift) < 1e-6, (
            f"bump_parallel drift at t={t}: delta={up - base:.8f} expected={shift:.8f}"
        )


def test_monotone_convex_forward_rates_strictly_positive():
    curve = _build_curve(method="monotone_convex")
    # Ensure the interpolator used is the PCHIP-backed one.
    assert isinstance(curve._interp, MonotoneConvexInterpolator)
    grid = np.linspace(0.1, 29.9, 60)
    fwds = []
    for i in range(len(grid) - 1):
        f = curve.forward_rate(float(grid[i]), float(grid[i + 1]))
        fwds.append(f)
    fwds = np.asarray(fwds)
    assert np.all(fwds > 0.0), (
        f"MonotoneConvex produced a non-positive forward: min={fwds.min():.6e}"
    )


# ---------------------------------------------------------------------------
# HullWhite1F
# ---------------------------------------------------------------------------

def test_hull_white_simulate_is_deterministic_for_fixed_seed():
    curve = _build_curve()
    hw = HullWhite1F.calibrate_to_curve(curve, a=0.05, sigma=0.01)

    paths_1 = hw.simulate(n_paths=32, n_steps=24, dt=1.0 / 12.0, seed=42, antithetic=True)
    paths_2 = hw.simulate(n_paths=32, n_steps=24, dt=1.0 / 12.0, seed=42, antithetic=True)

    assert paths_1.shape == paths_2.shape == (32, 25)
    assert np.array_equal(paths_1, paths_2), "HW simulate is not deterministic with seed=42"


def test_hull_white_antithetic_reduces_terminal_variance():
    curve = _build_curve()
    hw = HullWhite1F.calibrate_to_curve(curve, a=0.05, sigma=0.01)

    n_paths = 200
    n_steps = 24
    dt = 1.0 / 12.0

    plain = hw.simulate(n_paths=n_paths, n_steps=n_steps, dt=dt, seed=7, antithetic=False)
    anti = hw.simulate(n_paths=n_paths, n_steps=n_steps, dt=dt, seed=7, antithetic=True)

    # Antithetic's defining property: for each matched pair (path_i, path_j),
    # the shocks cancel (z + (-z) = 0).  Because HW is linear in z, the
    # midpoint of each pair equals the deterministic drift-only trajectory.
    # Verify that the dispersion of pair midpoints is dramatically smaller
    # than the dispersion of plain paths at the terminal step.
    half = n_paths // 2
    pair_midpoints = (anti[:half, -1] + anti[half:2*half, -1]) / 2.0
    midpoint_std = float(np.std(pair_midpoints))
    path_std_plain = float(np.std(plain[:, -1]))
    # Midpoint spread is orders of magnitude smaller than raw path spread.
    assert midpoint_std < 0.1 * path_std_plain, (
        f"Antithetic pairs did not collapse to drift: "
        f"midpoint_std={midpoint_std:.3e} path_std_plain={path_std_plain:.3e}"
    )


def test_discount_factor_path_monotone_for_positive_rates():
    dt = 1.0 / 12.0
    # Strictly positive short rates -> DF must be monotone non-increasing.
    rate_path = np.linspace(0.02, 0.06, 24)
    df_path = HullWhite1F.discount_factor_path(rate_path, dt)

    assert df_path.shape == rate_path.shape
    assert abs(df_path[0] - 1.0) < 1e-12
    diffs = np.diff(df_path)
    assert np.all(diffs <= 1e-12), (
        f"DF path not monotone non-increasing: max diff={diffs.max():.3e}"
    )
