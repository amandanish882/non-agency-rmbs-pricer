"""
Beta regression for loss-given-default (LGD / severity) on liquidated loans.

Model:
    mu_i       = sigmoid(x_i^T beta)          in (0, 1)
    y_i ~ Beta(mu_i * phi, (1 - mu_i) * phi)

We fit (beta, phi) by direct MLE with scipy.optimize.minimize (L-BFGS-B).
Inputs mapped to (0, 1) with a tiny epsilon clip so the Beta log-pdf is finite.

Features (per row of the liquidated-loan frame):
  - refreshed_ltv at liquidation (%)
  - hpi_drawdown (fractional, negative = drawdown)
  - months_to_liquidation
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

try:
    from scipy.optimize import minimize
    from scipy.special import gammaln
except Exception:  # pragma: no cover
    minimize = None  # type: ignore
    gammaln = None  # type: ignore


_FEATURE_COLS = ("refreshed_ltv", "hpi_drawdown", "months_to_liquidation")
_EPS = 1e-6


# ---------------------------------------------------------------------------
# Design matrix + log-likelihood
# ---------------------------------------------------------------------------

def _build_X(features: pd.DataFrame) -> np.ndarray:
    n = len(features)
    cols = [np.ones(n, dtype=float)]  # intercept
    for c in _FEATURE_COLS:
        if c in features.columns:
            cols.append(features[c].to_numpy(dtype=float))
        else:
            cols.append(np.zeros(n, dtype=float))
    X = np.stack(cols, axis=1)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X


def _sigmoid(z: np.ndarray) -> np.ndarray:
    # Numerically stable sigmoid.
    out = np.empty_like(z, dtype=float)
    pos = z >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[neg])
    out[neg] = ez / (1.0 + ez)
    return out


def _beta_neg_log_lik(params: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """Negative log-likelihood for a mean-precision Beta regression."""
    p = X.shape[1]
    beta = params[:p]
    # Ensure phi > 0 via softplus.
    phi_raw = params[p]
    phi = np.log1p(np.exp(phi_raw)) + 1e-3

    eta = X @ beta
    mu = _sigmoid(eta)
    mu = np.clip(mu, _EPS, 1.0 - _EPS)

    a = mu * phi
    b = (1.0 - mu) * phi

    # log Beta pdf = log Gamma(a+b) - log Gamma(a) - log Gamma(b)
    #              + (a-1) log y + (b-1) log(1-y)
    ll = (
        gammaln(a + b) - gammaln(a) - gammaln(b)
        + (a - 1.0) * np.log(y) + (b - 1.0) * np.log(1.0 - y)
    )
    return -float(np.sum(ll))


# ---------------------------------------------------------------------------
# SeverityBeta
# ---------------------------------------------------------------------------

@dataclass
class SeverityBeta:
    """Beta regression for LGD on liquidated loans."""

    coef_: Optional[np.ndarray] = None
    phi_: float = 1.0
    n_features_: int = 1 + len(_FEATURE_COLS)
    fitted: bool = False
    _provenance: Optional[str] = None

    def fit(
        self,
        liquidated_df: pd.DataFrame,
        target_col: str = "lgd",
    ) -> "SeverityBeta":
        if minimize is None or gammaln is None:
            raise RuntimeError("scipy is required for SeverityBeta.fit()")

        self._provenance = liquidated_df.attrs.get("_provenance")

        y = liquidated_df[target_col].to_numpy(dtype=float)
        y = np.clip(y, _EPS, 1.0 - _EPS)

        X = _build_X(liquidated_df)
        p = X.shape[1]
        self.n_features_ = p

        # Initial guess: intercept near logit(mean(y)); phi_raw small.
        mean_y = float(np.mean(y))
        x0 = np.zeros(p + 1, dtype=float)
        x0[0] = float(np.log(mean_y / (1.0 - mean_y)))
        x0[-1] = 0.5  # softplus(0.5) ~ 0.97 -> phi ~ 1

        result = minimize(
            _beta_neg_log_lik, x0,
            args=(X, y),
            method="L-BFGS-B",
            options={"maxiter": 200, "ftol": 1e-8},
        )
        params = result.x
        self.coef_ = params[:p]
        phi_raw = params[p]
        self.phi_ = float(np.log1p(np.exp(phi_raw)) + 1e-3)
        self.fitted = True
        return self

    def predict_lgd(self, features: pd.DataFrame) -> np.ndarray:
        if not self.fitted or self.coef_ is None:
            raise RuntimeError("SeverityBeta must be fit() before predict_lgd()")
        X = _build_X(features)
        eta = X @ self.coef_
        mu = _sigmoid(eta)
        # Strictly in (0, 1).
        return np.clip(mu, _EPS, 1.0 - _EPS)


# ---------------------------------------------------------------------------
# diagnose()
# ---------------------------------------------------------------------------

def diagnose(fitted_model: SeverityBeta, sample_df: pd.DataFrame) -> Dict:
    """Boundedness, monotonicity in LTV, residual skew."""
    out: Dict = {"fitted": bool(fitted_model.fitted)}
    if not fitted_model.fitted:
        return out

    preds = fitted_model.predict_lgd(sample_df)
    out["bounded_in_unit_interval"] = bool(
        np.all(preds > 0.0) and np.all(preds < 1.0)
    )
    out["pred_mean"] = float(np.mean(preds))
    out["pred_min"] = float(np.min(preds))
    out["pred_max"] = float(np.max(preds))

    # Monotonicity in refreshed LTV: synthetic sweep at sample means.
    base = {c: float(sample_df[c].mean()) if c in sample_df.columns else 0.0
            for c in _FEATURE_COLS}
    ltv_grid = np.linspace(40.0, 160.0, 13)
    rows = []
    for v in ltv_grid:
        row = dict(base)
        row["refreshed_ltv"] = float(v)
        rows.append(row)
    sweep = pd.DataFrame(rows)
    sweep_pred = fitted_model.predict_lgd(sweep)
    diffs = np.diff(sweep_pred)
    out["monotone_in_ltv"] = bool(np.all(diffs >= -1e-10))
    out["lgd_ltv_slope"] = float(sweep_pred[-1] - sweep_pred[0])

    # Residual skew (if target present in sample).
    if "lgd" in sample_df.columns:
        y = np.clip(sample_df["lgd"].to_numpy(dtype=float), _EPS, 1.0 - _EPS)
        resid = y - preds
        m = float(np.mean(resid))
        sd = float(np.std(resid))
        if sd > 0.0:
            skew = float(np.mean(((resid - m) / sd) ** 3))
        else:
            skew = 0.0
        out["residual_skew"] = skew

    return out
