"""
Pool-level cashflow engine for non-agency RMBS.

A Pool wraps a loan tape (already feature-enriched by
`module_b_models.features.build_feature_frame`) together with three
behavioral models:

    * prepay_model   -> monthly CPR per loan
    * credit_model   -> monthly CDR (default) per loan
    * severity_model -> loss-given-default per defaulted loan

Each month we:
    1. score all three models on current features + state
    2. move loans balance through scheduled amortization
    3. remove prepaid / defaulted principal
    4. accrue interest on the surviving balance
    5. realize losses after severity

Outputs are aggregated to pool-level cashflows with columns:
    month, scheduled_principal, scheduled_interest,
    prepay_principal, default_principal, recovery, loss,
    ending_balance

Reference implementation is pure-python / NumPy; no pricing_kernel hook
is strictly required here because the transition is cheap and
vectorized across loans.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

try:
    from shared.provenance import tag as _raw_tag

    def _prov_tag(df: pd.DataFrame, source: str) -> pd.DataFrame:
        # platform tag values are {real, real_subsampled, synthetic};
        # pool cashflows are model-generated -> synthetic, with origin
        # recorded in the free-form note.
        return _raw_tag(df, source="synthetic", note=source)
except Exception:  # pragma: no cover - provenance helper is optional
    def _prov_tag(df: pd.DataFrame, source: str) -> pd.DataFrame:
        df.attrs["source"] = source
        return df


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _as_array(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col in df.columns:
        return df[col].to_numpy(dtype=float, copy=True)
    return np.full(len(df), float(default))


def _cpr_to_smm(cpr: np.ndarray) -> np.ndarray:
    """Annual CPR -> monthly single-month-mortality."""
    cpr = np.clip(cpr, 0.0, 0.999)
    return 1.0 - (1.0 - cpr) ** (1.0 / 12.0)


def _cdr_to_mdr(cdr: np.ndarray) -> np.ndarray:
    cdr = np.clip(cdr, 0.0, 0.999)
    return 1.0 - (1.0 - cdr) ** (1.0 / 12.0)


def _scheduled_payment(bal: np.ndarray, wac_month: np.ndarray,
                       rem_term: np.ndarray) -> np.ndarray:
    """Standard level-pay mortgage amortization."""
    out = np.zeros_like(bal)
    mask = (bal > 0.0) & (rem_term > 0)
    r = wac_month[mask]
    n = rem_term[mask]
    b = bal[mask]
    # handle zero-rate edge case
    zero_r = r <= 1e-12
    pay = np.empty_like(r)
    if zero_r.any():
        pay[zero_r] = b[zero_r] / np.maximum(n[zero_r], 1)
    nz = ~zero_r
    if nz.any():
        pay[nz] = b[nz] * r[nz] / (1.0 - (1.0 + r[nz]) ** (-n[nz]))
    out[mask] = pay
    return out


# ---------------------------------------------------------------------------
# Pool dataclass
# ---------------------------------------------------------------------------

@dataclass
class Pool:
    """Stateful container for loan tape + behavioral models."""

    loan_tape: pd.DataFrame
    prepay_model: Any
    credit_model: Any
    severity_model: Any
    wac: float
    initial_balance: float
    _state: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        if self._state is None or self._state.empty:
            self._state = self._init_state(self.loan_tape)

    # ------------------------------------------------------------------
    def _init_state(self, tape: pd.DataFrame) -> pd.DataFrame:
        """Seed per-loan runtime state from the feature frame."""
        df = tape.copy()
        if "current_balance" not in df.columns:
            df["current_balance"] = _as_array(df, "upb", float(self.initial_balance) / max(len(df), 1))
        if "wac" not in df.columns:
            df["wac"] = self.wac
        if "remaining_term" not in df.columns:
            df["remaining_term"] = _as_array(df, "orig_term", 360.0)
        df["cum_loss"] = 0.0
        df["active"] = df["current_balance"] > 0.0
        return df

    # ------------------------------------------------------------------
    def _score_models(self, features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (cpr, cdr, lgd) arrays for each active loan."""
        n = len(features)

        try:
            cpr = np.asarray(self.prepay_model.predict_cpr(features), dtype=float)
        except Exception:
            cpr = np.full(n, 0.06)
        cpr = np.clip(cpr, 0.0, 0.999)

        try:
            probs = np.asarray(self.credit_model.predict_multi(features), dtype=float)
            if probs.ndim == 2 and probs.shape[1] >= 2:
                # assume column 1 = default hazard (monthly), anchor to annual
                cdr = 1.0 - (1.0 - np.clip(probs[:, 1], 0.0, 0.999)) ** 12
            else:
                cdr = np.full(n, 0.02)
        except Exception:
            cdr = np.full(n, 0.02)
        cdr = np.clip(cdr, 0.0, 0.999)

        try:
            lgd = np.asarray(self.severity_model.predict_lgd(features), dtype=float)
        except Exception:
            lgd = np.full(n, 0.35)
        lgd = np.clip(lgd, 0.0, 1.0)

        return cpr, cdr, lgd

    # ------------------------------------------------------------------
    def evolve_one_month(
        self,
        month_idx: int,
        short_rate: float,
        hpi_change: float,
        scenario: Optional[dict] = None,
    ) -> pd.DataFrame:
        """Advance per-loan state by one month; return a single-row pool CF."""
        scen = scenario or {}
        prepay_mult = float(scen.get("prepay_multiplier", 1.0))
        credit_mult = float(scen.get("credit_multiplier", 1.0))
        severity_add = float(scen.get("severity_add", 0.0))

        state = self._state
        active_mask = state["active"].to_numpy()
        if not active_mask.any():
            return self._empty_cf_row(month_idx)

        feat = state.loc[active_mask].copy()
        feat["short_rate"] = short_rate
        feat["hpi_change"] = hpi_change
        feat["month_idx"] = month_idx

        cpr, cdr, lgd = self._score_models(feat)
        cpr = np.clip(cpr * prepay_mult, 0.0, 0.999)
        cdr = np.clip(cdr * credit_mult, 0.0, 0.999)
        lgd = np.clip(lgd + severity_add, 0.0, 1.0)

        smm = _cpr_to_smm(cpr)
        mdr = _cdr_to_mdr(cdr)

        bal = feat["current_balance"].to_numpy(dtype=float)
        wac = feat["wac"].to_numpy(dtype=float) / 12.0
        rem = feat["remaining_term"].to_numpy(dtype=float)

        sched_pmt = _scheduled_payment(bal, wac, rem)
        sched_int = bal * wac
        sched_prin = np.clip(sched_pmt - sched_int, 0.0, bal)

        # Default first, then prepayment on survivors, then scheduled amort
        default_prin = bal * mdr
        bal_after_def = bal - default_prin
        prepay_prin = bal_after_def * smm
        bal_after_prepay = bal_after_def - prepay_prin
        sched_prin = np.minimum(sched_prin, bal_after_prepay)
        ending_bal = np.maximum(bal_after_prepay - sched_prin, 0.0)

        loss = default_prin * lgd
        recovery = default_prin - loss

        # write state back
        state.loc[active_mask, "current_balance"] = ending_bal
        state.loc[active_mask, "remaining_term"] = np.maximum(rem - 1.0, 0.0)
        state.loc[active_mask, "cum_loss"] = feat["cum_loss"].to_numpy() + loss
        state.loc[active_mask, "active"] = ending_bal > 1.0
        self._state = state

        row = {
            "month": int(month_idx),
            "scheduled_principal": float(sched_prin.sum()),
            "scheduled_interest": float(sched_int.sum()),
            "prepay_principal": float(prepay_prin.sum()),
            "default_principal": float(default_prin.sum()),
            "recovery": float(recovery.sum()),
            "loss": float(loss.sum()),
            "ending_balance": float(ending_bal.sum()),
        }
        return pd.DataFrame([row])

    # ------------------------------------------------------------------
    def project_cashflows(
        self,
        rate_path: np.ndarray,
        hpi_path: np.ndarray,
        horizon_months: int = 360,
        scenario: Optional[dict] = None,
    ) -> pd.DataFrame:
        """Project the full pool cashflow stream over `horizon_months`.

        `rate_path` and `hpi_path` must be at least `horizon_months` long.
        """
        # reset state each projection so Pool.project_cashflows is idempotent
        self._state = self._init_state(self.loan_tape)

        rate_path = np.asarray(rate_path, dtype=float)
        hpi_path = np.asarray(hpi_path, dtype=float)
        n = int(min(horizon_months, len(rate_path), len(hpi_path)))

        rows = []
        for m in range(n):
            row = self.evolve_one_month(
                month_idx=m,
                short_rate=float(rate_path[m]),
                hpi_change=float(hpi_path[m]),
                scenario=scenario,
            )
            rows.append(row)
            if not self._state["active"].any():
                break

        cf = pd.concat(rows, ignore_index=True) if rows else self._empty_cf_row(0)
        return _prov_tag(cf, source="module_b_pricing.pool.Pool.project_cashflows")

    # ------------------------------------------------------------------
    @staticmethod
    def _empty_cf_row(month_idx: int) -> pd.DataFrame:
        return pd.DataFrame([{
            "month": int(month_idx),
            "scheduled_principal": 0.0,
            "scheduled_interest": 0.0,
            "prepay_principal": 0.0,
            "default_principal": 0.0,
            "recovery": 0.0,
            "loss": 0.0,
            "ending_balance": 0.0,
        }])
