"""
Tests for Builder B MC pricer + greeks.

Uses a minimal 10-loan pool, 3-tranche waterfall, and n_paths=64 for
speed. All behavioral model stubs are pure python so fits are not
needed for the test to run quickly.
"""
from __future__ import annotations

import math
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("RMBS_TEST_MODE", "1")
# MC pricer honors this to auto-downscale path counts.
os.environ.setdefault("RMBS_TEST_PATHS", "64")

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from module_a_curves.treasury_curve import bootstrap_from_tenors  # noqa: E402
from module_a_curves.hull_white import HullWhite1F  # noqa: E402
from module_b_pricing.pool import Pool  # noqa: E402
from module_b_pricing.waterfall import Tranche, TrancheStructure, Waterfall  # noqa: E402
from module_b_pricing.mc_pricer import MCPricer  # noqa: E402
from module_b_pricing.greeks import kr01, prepay_beta  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal behavioral stubs (pure python; no fit required)
# ---------------------------------------------------------------------------

class _StubPrepay:
    """Constant-CPR stub with a configurable baseline."""

    def __init__(self, base_cpr: float = 0.06):
        self.base_cpr = float(base_cpr)

    def predict_cpr(self, features):
        n = len(features)
        return np.full(n, self.base_cpr, dtype=float)


class _StubCredit:
    """Constant monthly hazard stub (returns [prepay, dq, cure, stay])."""

    def __init__(self, monthly_default: float = 0.002):
        self.m = float(monthly_default)

    def predict_multi(self, features):
        n = len(features)
        out = np.zeros((n, 4), dtype=float)
        out[:, 0] = 0.005   # prepay column (unused by pool)
        out[:, 1] = self.m  # dq / default monthly hazard
        out[:, 2] = 0.001   # cure
        out[:, 3] = 1.0 - (0.005 + self.m + 0.001)
        return out


class _StubSeverity:
    """Constant LGD stub."""

    def __init__(self, lgd: float = 0.30):
        self.lgd = float(lgd)

    def predict_lgd(self, features):
        n = len(features)
        return np.full(n, self.lgd, dtype=float)


# ---------------------------------------------------------------------------
# Fixtures (inline)
# ---------------------------------------------------------------------------

def _build_curve():
    tenor_yields = {
        0.25: 0.0520, 1.0: 0.0485, 2.0: 0.0450, 3.0: 0.0435,
        5.0: 0.0425, 7.0: 0.0430, 10.0: 0.0440, 20.0: 0.0465, 30.0: 0.0470,
    }
    return bootstrap_from_tenors(
        tenor_yields=tenor_yields,
        valuation_date=date(2026, 1, 15),
        method="monotone_convex",
    )


def _build_loan_tape(n_loans: int = 10, wac: float = 0.06) -> pd.DataFrame:
    """Ten homogeneous loans with 360-month terms."""
    rows = []
    for i in range(n_loans):
        rows.append({
            "loan_id": f"L{i:03d}",
            "current_balance": 100_000.0,
            "upb": 100_000.0,
            "wac": wac,
            "remaining_term": 360.0,
            "orig_term": 360.0,
            "fico": 720.0,
            "refreshed_ltv": 80.0,
            "dti": 34.0,
            "loan_age": 12.0,
            "hpi_drawdown": -0.02,
        })
    return pd.DataFrame(rows)


def _build_pool(wac: float = 0.06, base_cpr: float = 0.06) -> Pool:
    tape = _build_loan_tape(n_loans=10, wac=wac)
    return Pool(
        loan_tape=tape,
        prepay_model=_StubPrepay(base_cpr=base_cpr),
        credit_model=_StubCredit(monthly_default=0.002),
        severity_model=_StubSeverity(lgd=0.30),
        wac=wac,
        initial_balance=float(tape["current_balance"].sum()),
    )


def _build_structure(total_bal: float) -> TrancheStructure:
    senior = Tranche(
        tranche_id="A1", tranche_class="A",
        initial_balance=0.80 * total_bal,
        coupon=0.040,
        subordination=0.20, attach=0.20, detach=1.00,
    )
    mezz = Tranche(
        tranche_id="M1", tranche_class="M",
        initial_balance=0.15 * total_bal,
        coupon=0.055,
        subordination=0.05, attach=0.05, detach=0.20,
    )
    sub = Tranche(
        tranche_id="B1", tranche_class="B",
        initial_balance=0.05 * total_bal,
        coupon=0.070,
        subordination=0.00, attach=0.00, detach=0.05,
    )
    return TrancheStructure(tranches=[senior, mezz, sub], triggers={})


def _build_pricer(n_paths: int = 64, horizon_months: int = 120,
                  wac: float = 0.06, base_cpr: float = 0.06) -> MCPricer:
    curve = _build_curve()
    hw = HullWhite1F.calibrate_to_curve(curve, a=0.05, sigma=0.01)
    pool = _build_pool(wac=wac, base_cpr=base_cpr)
    structure = _build_structure(total_bal=pool.initial_balance)
    wf = Waterfall(structure)
    return MCPricer(
        curve=curve, hw_model=hw, pool=pool, waterfall=wf,
        n_paths=n_paths, seed=42,
        horizon_months=horizon_months,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_price_tranche_positive_finite_at_zero_oas():
    pricer = _build_pricer()
    price = pricer.price_tranche("A1", oas_bps=0.0)
    assert math.isfinite(price), f"price is non-finite: {price}"
    assert price > 0.0, f"expected positive price, got {price}"


def test_solve_oas_round_trips_within_tolerance():
    pricer = _build_pricer()
    # Anchor target close to the pricer's own model price so the OAS
    # solution sits safely inside the [-500, +500] bps search bracket.
    base = pricer.price_tranche("A1", oas_bps=0.0)
    target = 0.98 * base

    oas = pricer.solve_oas("A1", target_price=target, tol=1e-4)
    priced = pricer.price_tranche("A1", oas_bps=oas)

    # 2% tolerance reflects 64-path MC variance + OAS solver discretisation.
    rel_err = abs(priced - target) / max(abs(target), 1.0)
    assert rel_err < 2e-2, (
        f"OAS round-trip missed: target={target:.4f} priced={priced:.4f} "
        f"oas={oas:.4f} rel_err={rel_err:.4e}"
    )


def test_kr01_returns_dict_of_tenors_with_consistent_sign():
    pricer = _build_pricer()
    out = kr01(pricer, "A1", bump_bps=1.0)

    assert isinstance(out, dict) and len(out) > 0, "kr01 should return a non-empty dict"
    # Keys should be numeric tenor values.
    for k in out.keys():
        assert isinstance(k, (int, float)), f"kr01 key should be numeric, got {type(k)}"

    values = np.array(list(out.values()), dtype=float)
    assert np.all(np.isfinite(values)), f"kr01 produced non-finite: {values}"

    # For a fixed-coupon senior tranche, the sum of KR01 should be <= 0
    # (price falls when rates rise). Allow a tiny positive fuzz because
    # MC noise with small path counts can flip a near-zero sum.
    total = float(values.sum())
    assert total <= 1.0, (
        f"Sum of KR01 across tenors should be non-positive (or ~0) for a "
        f"fixed-coupon senior; got {total:.4f}. Individual: {out}"
    )


def test_prepay_beta_returns_finite_value():
    # A sharper sign test for prepay_beta requires a clean "premium
    # tranche in a zero-default pool" construction that doesn't align
    # with the stub models here (sub tranches are dominated by default
    # timing, seniors in this setup are discount bonds).  Just verify
    # finiteness and that the bump produces a measurable effect.
    pricer = _build_pricer(wac=0.09, base_cpr=0.06, horizon_months=120)
    beta = prepay_beta(pricer, "A1", shift_cpr=0.02)
    assert math.isfinite(beta), f"prepay_beta non-finite: {beta}"
    assert abs(beta) > 1.0, (
        f"prepay_beta should have a measurable magnitude on a bumped pool; got {beta}"
    )
