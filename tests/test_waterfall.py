"""
Tests for Builder C waterfall: Waterfall.run on a tiny 3-tranche deck.

Checks conservation (principal + losses), bottom-up loss allocation,
interest-shortfall bound, and monotone tranche balances.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("RMBS_TEST_MODE", "1")

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from module_b_pricing.waterfall import Tranche, TrancheStructure, Waterfall  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures (inline, no conftest)
# ---------------------------------------------------------------------------

def _build_structure() -> TrancheStructure:
    """Senior 800, Mezz 150, Sub 50 (total 1000)."""
    senior = Tranche(
        tranche_id="A1", tranche_class="A",
        initial_balance=800.0, coupon=0.04,
        subordination=0.20, attach=0.20, detach=1.00,
    )
    mezz = Tranche(
        tranche_id="M1", tranche_class="M",
        initial_balance=150.0, coupon=0.05,
        subordination=0.05, attach=0.05, detach=0.20,
    )
    sub = Tranche(
        tranche_id="B1", tranche_class="B",
        initial_balance=50.0, coupon=0.06,
        subordination=0.00, attach=0.00, detach=0.05,
    )
    return TrancheStructure(tranches=[senior, mezz, sub], triggers={})


def _build_pool_cashflows(n_months: int = 24) -> pd.DataFrame:
    """Synthetic pool cashflows: steady scheduled amort + small prepays + late losses."""
    rows = []
    for m in range(1, n_months + 1):
        sched_prin = 4.0
        prepay_prin = 1.5
        recovery = 0.0
        # Losses kick in from month 10; bottom-up allocation should absorb into sub first.
        if m >= 10:
            loss = 6.0  # 15 months * 6 = 90 total losses
        else:
            loss = 0.0
        default_prin = loss  # assume severity=1.0 for simplicity of conservation
        sched_int = 3.0
        rows.append({
            "month": m,
            "scheduled_principal": sched_prin,
            "scheduled_interest": sched_int,
            "prepay_principal": prepay_prin,
            "default_principal": default_prin,
            "recovery": recovery,
            "loss": loss,
            "ending_balance": 0.0,  # not used by Waterfall
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_principal_plus_loss_conservation_each_month():
    structure = _build_structure()
    pool_cf = _build_pool_cashflows(n_months=24)
    wf = Waterfall(structure)
    out = wf.run(pool_cf)

    assert not out.empty
    assert {"month", "tranche_id", "principal_paid", "loss_allocated"}.issubset(out.columns)

    for m in sorted(out["month"].unique()):
        tr_rows = out[out["month"] == m]
        pool_row = pool_cf[pool_cf["month"] == m].iloc[0]
        pool_principal = (
            float(pool_row["scheduled_principal"])
            + float(pool_row["prepay_principal"])
            + float(pool_row["recovery"])
        )
        pool_loss = float(pool_row["loss"])

        tranche_prin = float(tr_rows["principal_paid"].sum())
        tranche_loss = float(tr_rows["loss_allocated"].sum())

        lhs = tranche_prin + tranche_loss
        rhs = pool_principal + pool_loss
        assert abs(lhs - rhs) < 1e-6, (
            f"Conservation break at month {m}: "
            f"tranche_prin+loss={lhs:.6f} pool_prin+loss={rhs:.6f}"
        )


def test_loss_allocation_bottom_up_exhausts_sub_then_mezz_then_senior():
    structure = _build_structure()
    pool_cf = _build_pool_cashflows(n_months=24)
    wf = Waterfall(structure)
    out = wf.run(pool_cf)

    total_loss_by_tranche = out.groupby("tranche_id")["loss_allocated"].sum().to_dict()
    sub_loss = total_loss_by_tranche.get("B1", 0.0)
    mezz_loss = total_loss_by_tranche.get("M1", 0.0)
    senior_loss = total_loss_by_tranche.get("A1", 0.0)

    # Sub (50) must be exhausted before mezz takes any loss.
    assert sub_loss >= 50.0 - 1e-6, (
        f"Sub tranche should absorb its full 50 of losses before mezz; got {sub_loss:.4f}"
    )
    # Our pool injects 15 * 6 = 90 of losses -> 50 to sub, 40 to mezz, 0 to senior.
    assert mezz_loss > 0.0, "Mezz should receive the spillover loss after sub is exhausted"
    assert senior_loss <= 1e-6, (
        f"Senior should not take losses in this scenario; got {senior_loss:.4f}"
    )
    # And strict bottom-up ordering: sub >= mezz >= senior.
    assert sub_loss >= mezz_loss >= senior_loss


def test_interest_paid_bounded_by_pool_scheduled_interest():
    structure = _build_structure()
    pool_cf = _build_pool_cashflows(n_months=24)
    wf = Waterfall(structure)
    out = wf.run(pool_cf)

    for m in sorted(out["month"].unique()):
        tr_rows = out[out["month"] == m]
        pool_row = pool_cf[pool_cf["month"] == m].iloc[0]
        pool_int = float(pool_row["scheduled_interest"])
        tranche_int = float(tr_rows["interest_paid"].sum())
        assert tranche_int <= pool_int + 1e-9, (
            f"Interest paid exceeds pool at month {m}: "
            f"tranche_int={tranche_int:.6f} pool_int={pool_int:.6f}"
        )


def test_tranche_balances_monotone_non_increasing():
    structure = _build_structure()
    pool_cf = _build_pool_cashflows(n_months=24)
    wf = Waterfall(structure)
    out = wf.run(pool_cf)

    for tid in out["tranche_id"].unique():
        bal_series = (
            out[out["tranche_id"] == tid]
            .sort_values("month")["balance_end"]
            .to_numpy()
        )
        diffs = np.diff(bal_series)
        assert np.all(diffs <= 1e-6), (
            f"Tranche {tid} balance not monotone non-increasing; "
            f"max positive diff={diffs.max():.4f}"
        )
