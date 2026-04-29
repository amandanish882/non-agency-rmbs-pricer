"""
Discrete-monthly logit prepayment hazard with S-curve + burnout damping.

Features:
  - rate_incentive (bps): linear term + natural cubic spline basis (3 knots)
  - burnout (cumulative refi opportunity exposure)
  - seasoning bucket (new / seasoned / aged)
  - state fixed effects
  - loan purpose categorical

Predicted probability is Platt-calibrated (1-d logistic on the raw score)
then converted from monthly hazard to monthly CPR. Callers get the CPR back.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, brier_score_loss
except Exception:  # pragma: no cover
    LogisticRegression = None  # type: ignore
    roc_auc_score = None  # type: ignore
    brier_score_loss = None  # type: ignore


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------

_SPLINE_KNOTS_BPS = np.array([-100.0, 0.0, 100.0], dtype=float)
_SEASONING_BUCKETS = ("new", "seasoned", "aged")
_DEFAULT_PURPOSES = ("purchase", "rate_term", "cashout")


def _seasoning_bucket(age_months: float) -> str:
    if age_months < 12:
        return "new"
    if age_months < 60:
        return "seasoned"
    return "aged"


def _cubic_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Truncated-power cubic basis (x-k)_+^3 for each knot; returns (n, K)."""
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    k = np.asarray(knots, dtype=float).reshape(1, -1)
    return np.maximum(x - k, 0.0) ** 3


def _build_feature_matrix(
    df: pd.DataFrame,
    state_levels: List[str],
    purpose_levels: List[str],
) -> np.ndarray:
    """Assemble a numeric design matrix from a feature frame.

    Missing categorical values drop to the first level; missing numerics
    are filled with 0.
    """
    n = len(df)

    incentive = df.get("rate_incentive", pd.Series(np.zeros(n))).to_numpy(dtype=float)
    burnout = df.get("burnout", pd.Series(np.zeros(n))).to_numpy(dtype=float)
    loan_age = df.get("loan_age", pd.Series(np.zeros(n))).to_numpy(dtype=float)

    # Spline basis on incentive.
    spline = _cubic_basis(incentive, _SPLINE_KNOTS_BPS)

    # Seasoning one-hot (drop first = "new" as reference).
    seasoning = np.array([_seasoning_bucket(a) for a in loan_age])
    seasoning_dummies = np.stack(
        [(seasoning == b).astype(float) for b in _SEASONING_BUCKETS[1:]], axis=1,
    )

    # State FE (drop first as reference).
    state_vals = df.get("state", pd.Series([state_levels[0]] * n)).astype(str).to_numpy()
    state_dummies = np.stack(
        [(state_vals == s).astype(float) for s in state_levels[1:]], axis=1,
    ) if len(state_levels) > 1 else np.zeros((n, 0))

    # Purpose one-hot (drop first).
    if "loan_purpose" in df.columns:
        purpose_vals = df["loan_purpose"].astype(str).to_numpy()
    else:
        purpose_vals = np.array([purpose_levels[0]] * n)
    purpose_dummies = np.stack(
        [(purpose_vals == p).astype(float) for p in purpose_levels[1:]], axis=1,
    ) if len(purpose_levels) > 1 else np.zeros((n, 0))

    # Interaction: burnout dampens incentive.
    incentive_burnout = (incentive * burnout).reshape(-1, 1)

    return np.hstack([
        incentive.reshape(-1, 1),
        spline,
        burnout.reshape(-1, 1),
        incentive_burnout,
        seasoning_dummies,
        state_dummies,
        purpose_dummies,
    ])


# ---------------------------------------------------------------------------
# PrepayHazard
# ---------------------------------------------------------------------------

@dataclass
class PrepayHazard:
    """Logit monthly prepayment hazard with Platt calibration."""

    # Post-fit state:
    model: Optional[object] = None
    platt_a: float = 1.0
    platt_b: float = 0.0
    state_levels: List[str] = field(default_factory=list)
    purpose_levels: List[str] = field(default_factory=lambda: list(_DEFAULT_PURPOSES))
    fitted: bool = False
    _provenance: Optional[str] = None

    # ---- fit --------------------------------------------------------------

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = "prepaid_next_month",
    ) -> "PrepayHazard":
        if LogisticRegression is None:
            raise RuntimeError("scikit-learn is required for PrepayHazard.fit()")

        # Preserve provenance from input attrs if present.
        self._provenance = df.attrs.get("_provenance")

        y = df[target_col].astype(int).to_numpy()

        # Learn category levels from the frame.
        if "state" in df.columns:
            self.state_levels = sorted(df["state"].astype(str).unique().tolist())
        else:
            self.state_levels = ["NA"]
        if "loan_purpose" in df.columns:
            self.purpose_levels = sorted(df["loan_purpose"].astype(str).unique().tolist())
        else:
            self.purpose_levels = list(_DEFAULT_PURPOSES)

        X = _build_feature_matrix(df, self.state_levels, self.purpose_levels)

        self.model = LogisticRegression(
            solver="lbfgs", max_iter=200, C=1.0,
        )
        self.model.fit(X, y)

        # Platt calibration: logistic of the score against y.
        raw_scores = self.model.decision_function(X)
        self.platt_a, self.platt_b = _fit_platt(raw_scores, y)
        self.fitted = True
        return self

    # ---- predict ----------------------------------------------------------

    def _predict_hazard(self, features: pd.DataFrame) -> np.ndarray:
        if not self.fitted or self.model is None:
            raise RuntimeError("PrepayHazard must be fit() before predict_cpr()")
        X = _build_feature_matrix(features, self.state_levels, self.purpose_levels)
        raw = self.model.decision_function(X)
        # Platt-calibrated probability.
        z = self.platt_a * raw + self.platt_b
        return 1.0 / (1.0 + np.exp(-z))

    def predict_cpr(self, features: pd.DataFrame) -> np.ndarray:
        """Annualised CPR from monthly single-month mortality (SMM)."""
        smm = self._predict_hazard(features)
        smm = np.clip(smm, 1e-9, 1.0 - 1e-9)
        cpr = 1.0 - (1.0 - smm) ** 12
        return cpr

    # ---- S-curve shape ----------------------------------------------------

    def s_curve(
        self, incentive_bps: np.ndarray, burnout: float = 0.0,
    ) -> np.ndarray:
        """Pure S-curve shape: monthly SMM as a function of incentive (bps).

        Uses the fitted coefficients on the incentive terms if available,
        else a sensible placeholder so plotting/diagnostics work unfitted.
        """
        x = np.asarray(incentive_bps, dtype=float)

        if self.fitted and self.model is not None:
            coef = self.model.coef_[0]
            intercept = float(self.model.intercept_[0])

            # Column layout: [incentive, spline(3), burnout, incentive*burnout, ...]
            b_inc = float(coef[0])
            b_spl = coef[1:4].astype(float)
            b_burn = float(coef[4])
            b_inter = float(coef[5])

            spline = _cubic_basis(x, _SPLINE_KNOTS_BPS)
            linpred = (
                intercept
                + b_inc * x
                + spline @ b_spl
                + b_burn * burnout
                + b_inter * x * burnout
            )
            z = self.platt_a * linpred + self.platt_b
            return 1.0 / (1.0 + np.exp(-z))

        # Unfitted placeholder: steep logistic, burnout damps slope.
        slope = 0.02 * (1.0 - 0.5 * min(max(burnout, 0.0), 1.0))
        return 1.0 / (1.0 + np.exp(-slope * x))


# ---------------------------------------------------------------------------
# Platt calibration helper
# ---------------------------------------------------------------------------

def _fit_platt(scores: np.ndarray, y: np.ndarray) -> tuple:
    """Platt scaling: fit P(y=1) = sigmoid(a * score + b) by logistic regression."""
    if LogisticRegression is None:
        return 1.0, 0.0
    s = np.asarray(scores, dtype=float).reshape(-1, 1)
    lr = LogisticRegression(solver="lbfgs", max_iter=200)
    try:
        lr.fit(s, y.astype(int))
        return float(lr.coef_[0, 0]), float(lr.intercept_[0])
    except Exception:
        return 1.0, 0.0


# ---------------------------------------------------------------------------
# diagnose()
# ---------------------------------------------------------------------------

def diagnose(fitted_model: PrepayHazard, sample_df: pd.DataFrame) -> Dict:
    """Key diagnostics: AUC, Brier, S-curve monotonicity, burnout damping."""
    out: Dict = {"fitted": bool(fitted_model.fitted)}

    target_col = "prepaid_next_month"
    if fitted_model.fitted and target_col in sample_df.columns:
        probs = fitted_model._predict_hazard(sample_df)
        y = sample_df[target_col].astype(int).to_numpy()
        if roc_auc_score is not None and len(np.unique(y)) > 1:
            out["auc"] = float(roc_auc_score(y, probs))
        if brier_score_loss is not None:
            out["brier"] = float(brier_score_loss(y, probs))

    # S-curve monotonicity across incentive in bps with burnout = 0.
    grid = np.linspace(-200.0, 400.0, 61)
    s0 = fitted_model.s_curve(grid, burnout=0.0)
    monotone = bool(np.all(np.diff(s0) >= -1e-10))
    out["s_curve_monotone_burnout0"] = monotone
    out["s_curve_min"] = float(np.min(s0))
    out["s_curve_max"] = float(np.max(s0))

    # Burnout damping: difference in range(S) burnout 0 vs 1.
    s1 = fitted_model.s_curve(grid, burnout=1.0)
    out["burnout_damping"] = float((s0.max() - s0.min()) - (s1.max() - s1.min()))

    return out
