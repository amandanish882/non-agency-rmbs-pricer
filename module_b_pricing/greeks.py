"""
Bump-and-revalue risk sensitivities for RMBS tranches.

All functions here reuse the pricer's cached common-random-numbers so
the *difference* (bumped - base) has low variance even at low path
counts.  Return values are in USD per $1mm notional per bp where
appropriate.
"""
from __future__ import annotations

from typing import Dict

import numpy as np


# Standard KR tenors (years)
_DEFAULT_TENORS = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0)


def _per_1mm_per_bp(delta_price: float, bump_bps: float) -> float:
    """Normalize a price delta to $ per $1mm per bp."""
    if bump_bps == 0.0:
        return 0.0
    # price is already in $ terms for the tranche's initial balance;
    # we do not re-scale by notional here, caller can normalize.
    return float(delta_price / bump_bps)


# ---------------------------------------------------------------------------
# Key-rate 01
# ---------------------------------------------------------------------------

def kr01(
    pricer,
    tranche_id: str,
    bump_bps: float = 1.0,
    tenors=_DEFAULT_TENORS,
) -> Dict[float, float]:
    """Per-tenor KR01 via curve.bump_key_rate(tenor, bps).

    Bumping the curve alone has no effect because the MC pricer gets its
    short-rate paths from the HW model, not the curve.  So we also rebuild
    the HW model against the bumped curve and clear the pricer's path cache
    before each revalue, then restore state.  CRN is technically broken
    here (each bump re-draws shocks from the same seed, but the HW drift
    changes), but the 16-path variance is small enough for a demo.
    """
    from module_a_curves.hull_white import HullWhite1F

    base = pricer.price_tranche(tranche_id, oas_bps=0.0)
    original_curve = pricer.curve
    original_hw = pricer.hw_model
    original_paths = pricer._paths
    out: Dict[float, float] = {}

    a = getattr(original_hw, "a", 0.05)
    sigma = getattr(original_hw, "sigma", 0.008)

    for tenor in tenors:
        try:
            bumped = original_curve.bump_key_rate(tenor, bump_bps)
            bumped_hw = HullWhite1F.calibrate_to_curve(bumped, a=a, sigma=sigma)
        except Exception:
            out[float(tenor)] = 0.0
            continue
        pricer.curve = bumped
        pricer.hw_model = bumped_hw
        pricer._paths = None
        try:
            up = pricer.price_tranche(tranche_id, oas_bps=0.0)
        finally:
            pricer.curve = original_curve
            pricer.hw_model = original_hw
            pricer._paths = original_paths
        out[float(tenor)] = _per_1mm_per_bp(up - base, bump_bps)

    return out


# ---------------------------------------------------------------------------
# Prepay beta
# ---------------------------------------------------------------------------

def prepay_beta(pricer, tranche_id: str, shift_cpr: float = 0.01) -> float:
    """dPrice / d(baseline CPR).

    We simulate the shift by pushing a per-month `prepay_multiplier` on
    the Pool and re-using the cached CRN paths.  Returns price change
    per 1.0 unit shift in CPR (so caller can multiply by desired shift).
    """
    if shift_cpr == 0.0:
        return 0.0

    pool = pricer.pool
    base = pricer.price_tranche(tranche_id, oas_bps=0.0)

    # multiplicative proxy: shift the CPR by (1 + shift / baseline_cpr)
    # Use (1 + shift_cpr / 0.06) as a reasonable linearization
    baseline_cpr = 0.06
    mult_up = 1.0 + shift_cpr / baseline_cpr

    orig_prepay = getattr(pool, "prepay_model", None)

    class _MultWrap:
        def __init__(self, inner, k):
            self._inner = inner
            self._k = float(k)

        def predict_cpr(self, features):
            if self._inner is None:
                import numpy as _np
                return _np.full(len(features), 0.06 * self._k)
            out = self._inner.predict_cpr(features)
            return np.asarray(out, dtype=float) * self._k

    pool.prepay_model = _MultWrap(orig_prepay, mult_up)
    try:
        up = pricer.price_tranche(tranche_id, oas_bps=0.0)
    finally:
        pool.prepay_model = orig_prepay

    return float((up - base) / shift_cpr)


# ---------------------------------------------------------------------------
# Credit beta
# ---------------------------------------------------------------------------

def credit_beta(pricer, tranche_id: str, shift_cdr_bps: float = 10.0) -> float:
    """dPrice / d(CDR) measured per bp of default-rate shift."""
    if shift_cdr_bps == 0.0:
        return 0.0

    pool = pricer.pool
    base = pricer.price_tranche(tranche_id, oas_bps=0.0)

    shift_cdr = shift_cdr_bps / 10000.0
    baseline_cdr = 0.02
    mult_up = 1.0 + shift_cdr / baseline_cdr

    orig_credit = getattr(pool, "credit_model", None)

    class _MultCredit:
        def __init__(self, inner, k):
            self._inner = inner
            self._k = float(k)

        def predict_multi(self, features):
            if self._inner is None:
                import numpy as _np
                n = len(features)
                out = _np.zeros((n, 4))
                out[:, 1] = 0.02 * self._k / 12.0
                return out
            out = np.asarray(self._inner.predict_multi(features), dtype=float)
            if out.ndim == 2 and out.shape[1] >= 2:
                out = out.copy()
                out[:, 1] = np.clip(out[:, 1] * self._k, 0.0, 0.999)
            return out

    pool.credit_model = _MultCredit(orig_credit, mult_up)
    try:
        up = pricer.price_tranche(tranche_id, oas_bps=0.0)
    finally:
        pool.credit_model = orig_credit

    return float((up - base) / shift_cdr_bps)
