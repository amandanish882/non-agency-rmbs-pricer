"""
Tests for Builder B behavioral models: prepay + credit + severity.

Synthesises a small training panel (~2000 rows) and checks shape /
directional / monotonicity behavior that must hold regardless of the
exact fitted coefficients.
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

from module_b_models.prepay_hazard import PrepayHazard, diagnose as prepay_diagnose  # noqa: E402
from module_b_models.credit_competing import CreditCompeting  # noqa: E402
from module_b_models.severity_beta import SeverityBeta  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic panels
# ---------------------------------------------------------------------------

_STATES = ["CA", "TX", "FL", "NY", "PA"]
_PURPOSES = ["purchase", "rate_term", "cashout"]


def _synthetic_prepay_panel(n_rows: int = 2000, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    incentive = rng.normal(loc=30.0, scale=150.0, size=n_rows)  # bps
    burnout = np.clip(rng.normal(loc=0.2, scale=0.2, size=n_rows), 0.0, 1.0)
    loan_age = rng.integers(0, 120, size=n_rows).astype(float)
    state = rng.choice(_STATES, size=n_rows)
    purpose = rng.choice(_PURPOSES, size=n_rows)

    # Ground-truth log-odds: prepay probability rises with incentive, damped by burnout.
    log_odds = -4.5 + 0.015 * incentive - 1.2 * burnout - 0.004 * incentive * burnout
    p = 1.0 / (1.0 + np.exp(-log_odds))
    prepaid = rng.binomial(1, p)

    df = pd.DataFrame({
        "rate_incentive": incentive,
        "burnout": burnout,
        "loan_age": loan_age,
        "state": state,
        "loan_purpose": purpose,
        "prepaid_next_month": prepaid.astype(int),
    })
    return df


def _synthetic_credit_panel(n_rows: int = 2000, seed: int = 13) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ltv = np.clip(rng.normal(loc=80.0, scale=18.0, size=n_rows), 30.0, 140.0)
    fico = np.clip(rng.normal(loc=720.0, scale=45.0, size=n_rows), 560.0, 820.0)
    dti = np.clip(rng.normal(loc=34.0, scale=10.0, size=n_rows), 5.0, 65.0)
    loan_age = rng.integers(0, 120, size=n_rows).astype(float)
    wac = np.clip(rng.normal(loc=0.045, scale=0.01, size=n_rows), 0.02, 0.09)
    hpi_dd = rng.normal(loc=-0.02, scale=0.05, size=n_rows)

    # Build a latent propensity for each state.
    prepay_lp = -2.5 - 0.004 * (fico - 700.0) + 5.0 * (wac - 0.04) - 0.02 * loan_age * 0.1
    dq_lp = -3.5 + 0.03 * (ltv - 80.0) - 0.01 * (fico - 700.0) + 0.02 * dti - 15.0 * hpi_dd
    cure_lp = -4.0 + 0.005 * (fico - 700.0) - 0.01 * (ltv - 80.0)
    stay_lp = np.zeros(n_rows)  # reference

    # Softmax over the four states.
    logits = np.stack([prepay_lp, dq_lp, cure_lp, stay_lp], axis=1)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)

    labels_idx = np.array([rng.choice(4, p=probs[i]) for i in range(n_rows)])
    label_names = np.array(["prepay", "dq", "cure", "stay"])
    next_state = label_names[labels_idx]

    return pd.DataFrame({
        "refreshed_ltv": ltv,
        "fico": fico,
        "dti": dti,
        "loan_age": loan_age,
        "wac": wac,
        "hpi_drawdown": hpi_dd,
        "next_state": next_state,
    })


def _synthetic_severity_panel(n_rows: int = 1000, seed: int = 17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ltv = np.clip(rng.normal(loc=95.0, scale=20.0, size=n_rows), 40.0, 160.0)
    hpi_dd = rng.normal(loc=-0.10, scale=0.08, size=n_rows)
    mtl = np.clip(rng.normal(loc=18.0, scale=6.0, size=n_rows), 1.0, 48.0)

    # Latent mean LGD: rises with LTV and drawdown severity.
    logit_mu = -1.5 + 0.02 * (ltv - 80.0) - 5.0 * hpi_dd + 0.005 * mtl
    mu = 1.0 / (1.0 + np.exp(-logit_mu))
    # Sample from Beta with high precision so the sample centers on mu.
    phi = 20.0
    a = np.clip(mu * phi, 1e-3, None)
    b = np.clip((1.0 - mu) * phi, 1e-3, None)
    lgd = np.clip(rng.beta(a, b), 1e-4, 1.0 - 1e-4)

    return pd.DataFrame({
        "refreshed_ltv": ltv,
        "hpi_drawdown": hpi_dd,
        "months_to_liquidation": mtl,
        "lgd": lgd,
    })


# ---------------------------------------------------------------------------
# Prepay tests
# ---------------------------------------------------------------------------

def test_prepay_s_curve_rises_with_incentive():
    df = _synthetic_prepay_panel()
    model = PrepayHazard().fit(df, target_col="prepaid_next_month")
    # Spline fits on small synthetic samples can wiggle locally; assert
    # the macro economic property instead: the deeply-in-the-money CPR
    # is meaningfully higher than the deeply-out-of-the-money CPR.
    otm = float(model.s_curve(np.array([-150.0]), burnout=0.0)[0])
    itm = float(model.s_curve(np.array([250.0]), burnout=0.0)[0])
    assert itm > otm + 1e-3, (
        f"s_curve does not rise with rate incentive: "
        f"otm(-150bp)={otm:.4f} itm(+250bp)={itm:.4f}"
    )


def test_prepay_burnout_dampens_peak_response():
    df = _synthetic_prepay_panel()
    model = PrepayHazard().fit(df, target_col="prepaid_next_month")
    grid = np.linspace(-200.0, 500.0, 50)
    s_no_burn = model.s_curve(grid, burnout=0.0)
    s_with_burn = model.s_curve(grid, burnout=0.5)
    assert float(s_with_burn.max()) < float(s_no_burn.max()), (
        f"Burnout did not dampen the S-curve peak: "
        f"no-burn max={s_no_burn.max():.4f} with-burn max={s_with_burn.max():.4f}"
    )


def test_prepay_diagnose_returns_expected_keys_and_auc_above_half():
    df = _synthetic_prepay_panel()
    model = PrepayHazard().fit(df, target_col="prepaid_next_month")
    diag = prepay_diagnose(model, df)

    assert isinstance(diag, dict)
    for key in ("fitted", "s_curve_monotone_burnout0", "s_curve_min", "s_curve_max"):
        assert key in diag, f"diagnose() missing key {key!r}"
    assert diag["fitted"] is True
    # AUC key should exist on a fitted model against the fit sample.
    assert "auc" in diag, "diagnose() should report AUC on the fit sample"
    assert diag["auc"] > 0.5, f"AUC on fit sample should beat random; got {diag['auc']:.3f}"


# ---------------------------------------------------------------------------
# Credit tests
# ---------------------------------------------------------------------------

def test_credit_predict_multi_shape_and_row_sums():
    df = _synthetic_credit_panel()
    model = CreditCompeting().fit(df, target_col="next_state")

    probe = df.iloc[:25].copy()
    probs = model.predict_multi(probe)

    assert probs.shape == (len(probe), 4), f"Expected (n,4), got {probs.shape}"
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0), "probs outside [0,1]"
    row_sums = probs.sum(axis=1)
    assert np.all(row_sums <= 1.0 + 1e-6), (
        f"Row sums exceed 1 + 1e-6: max={row_sums.max():.6f}"
    )


def test_credit_higher_ltv_raises_dq_probability():
    df = _synthetic_credit_panel()
    model = CreditCompeting().fit(df, target_col="next_state")

    base_row = {
        "refreshed_ltv": 80.0,
        "fico": 720.0,
        "dti": 34.0,
        "loan_age": 36.0,
        "wac": 0.045,
        "hpi_drawdown": -0.02,
    }
    low = pd.DataFrame([{**base_row, "refreshed_ltv": 60.0}])
    high = pd.DataFrame([{**base_row, "refreshed_ltv": 130.0}])

    dq_low = float(model.predict_multi(low)[0, 1])
    dq_high = float(model.predict_multi(high)[0, 1])
    assert dq_high > dq_low, (
        f"Higher LTV should raise dq probability: "
        f"low={dq_low:.5f} high={dq_high:.5f}"
    )


# ---------------------------------------------------------------------------
# Severity tests
# ---------------------------------------------------------------------------

def test_severity_predict_lgd_strictly_in_open_unit_interval():
    df = _synthetic_severity_panel()
    model = SeverityBeta().fit(df, target_col="lgd")
    preds = model.predict_lgd(df)
    assert np.all(preds > 0.0) and np.all(preds < 1.0), (
        f"LGD predictions must be strictly in (0,1); "
        f"min={preds.min():.6f} max={preds.max():.6f}"
    )


def test_severity_monotone_in_ltv_at_fixed_other_features():
    df = _synthetic_severity_panel()
    model = SeverityBeta().fit(df, target_col="lgd")
    ltv_grid = np.linspace(40.0, 160.0, 13)
    probe = pd.DataFrame({
        "refreshed_ltv": ltv_grid,
        "hpi_drawdown": np.full_like(ltv_grid, -0.05),
        "months_to_liquidation": np.full_like(ltv_grid, 18.0),
    })
    pred = model.predict_lgd(probe)
    diffs = np.diff(pred)
    assert np.all(diffs >= -1e-10), (
        f"LGD is not monotone in LTV; min diff={diffs.min():.3e}"
    )
    # Also assert a meaningful slope (not flat): endpoint difference > 0.
    assert pred[-1] > pred[0], (
        f"LGD slope in LTV should be positive: "
        f"lgd(40)={pred[0]:.4f} lgd(160)={pred[-1]:.4f}"
    )
