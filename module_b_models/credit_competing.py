"""
Competing-risks multinomial hazard: prepay, 60+ DQ transition, cure, stay-current.

Uses multinomial logistic regression (softmax) over shared loan-level covariates:
refreshed LTV, FICO, DTI, loan age, current rate, HPI drawdown. The absorbing
"stay" state is the residual, which keeps the row-sum at exactly 1.0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
except Exception:  # pragma: no cover
    LogisticRegression = None  # type: ignore
    roc_auc_score = None  # type: ignore


_STATES = ("prepay", "dq", "cure", "stay")
_STATE_INDEX = {s: i for i, s in enumerate(_STATES)}
_FEATURE_COLS = (
    "refreshed_ltv", "fico", "dti", "loan_age", "wac", "hpi_drawdown",
)


def _build_X(features: pd.DataFrame) -> np.ndarray:
    n = len(features)
    cols = []
    for c in _FEATURE_COLS:
        if c in features.columns:
            cols.append(features[c].to_numpy(dtype=float))
        else:
            cols.append(np.zeros(n, dtype=float))
    X = np.stack(cols, axis=1)
    # Impute NaNs with column means (fallback 0).
    col_means = np.nanmean(X, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    inds = np.where(np.isnan(X))
    if inds[0].size:
        X[inds] = np.take(col_means, inds[1])
    return X


@dataclass
class CreditCompeting:
    """Multinomial competing-risks hazard over {prepay, dq, cure, stay}."""

    model: Optional[object] = None
    classes_: List[str] = field(default_factory=list)
    fitted: bool = False
    _provenance: Optional[str] = None

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = "next_state",
    ) -> "CreditCompeting":
        if LogisticRegression is None:
            raise RuntimeError("scikit-learn is required for CreditCompeting.fit()")

        self._provenance = df.attrs.get("_provenance")

        y_raw = df[target_col].astype(str).to_numpy()
        # Ensure all 4 states are represented; any unseen will just receive no
        # column from sklearn, so pre-pad with synthetic examples per missing class.
        X = _build_X(df)
        classes_seen = sorted(set(y_raw.tolist()))
        missing = [s for s in _STATES if s not in classes_seen]
        if missing:
            pad_X = np.tile(X.mean(axis=0, keepdims=True), (len(missing), 1))
            X = np.vstack([X, pad_X])
            y_raw = np.concatenate([y_raw, np.array(missing)])

        self.model = LogisticRegression(solver="lbfgs", max_iter=300)
        self.model.fit(X, y_raw)
        # Fix column ordering to _STATES.
        self.classes_ = list(self.model.classes_)
        self.fitted = True
        return self

    def predict_multi(self, features: pd.DataFrame) -> np.ndarray:
        """Return an (n, 4) matrix of probabilities ordered per _STATES."""
        if not self.fitted or self.model is None:
            raise RuntimeError("CreditCompeting must be fit() before predict_multi()")

        X = _build_X(features)
        proba = self.model.predict_proba(X)

        n = proba.shape[0]
        out = np.zeros((n, 4), dtype=float)
        for j, cls in enumerate(self.classes_):
            if cls in _STATE_INDEX:
                out[:, _STATE_INDEX[cls]] = proba[:, j]

        # Renormalise (defensive) so rows sum to 1.
        row_sums = out.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums <= 0, 1.0, row_sums)
        out = out / row_sums
        return out


# ---------------------------------------------------------------------------
# diagnose()
# ---------------------------------------------------------------------------

def diagnose(fitted_model: CreditCompeting, sample_df: pd.DataFrame) -> Dict:
    """Per-state AUC, sum-to-one check, directional sanity."""
    out: Dict = {"fitted": bool(fitted_model.fitted)}
    if not fitted_model.fitted:
        return out

    probs = fitted_model.predict_multi(sample_df)
    out["row_sum_mean"] = float(probs.sum(axis=1).mean())
    out["row_sum_sumto1"] = bool(np.allclose(probs.sum(axis=1), 1.0, atol=1e-6))

    target_col = "next_state"
    if target_col in sample_df.columns and roc_auc_score is not None:
        y_raw = sample_df[target_col].astype(str).to_numpy()
        aucs: Dict[str, float] = {}
        for i, s in enumerate(_STATES):
            y_bin = (y_raw == s).astype(int)
            if len(np.unique(y_bin)) > 1:
                try:
                    aucs[s] = float(roc_auc_score(y_bin, probs[:, i]))
                except Exception:
                    pass
        out["auc_per_state"] = aucs

    # Directional sanity: sweep refreshed LTV and FICO on a small synthetic
    # frame built from the sample means.
    synth_base = {c: float(sample_df[c].mean()) if c in sample_df.columns else 0.0
                  for c in _FEATURE_COLS}
    dq_col = _STATE_INDEX["dq"]

    def _probe_dq(col: str, values: np.ndarray) -> np.ndarray:
        rows = []
        for v in values:
            row = dict(synth_base)
            row[col] = float(v)
            rows.append(row)
        synth = pd.DataFrame(rows)
        return fitted_model.predict_multi(synth)[:, dq_col]

    ltv_grid = np.linspace(40.0, 130.0, 10)
    fico_grid = np.linspace(550.0, 820.0, 10)
    dq_vs_ltv = _probe_dq("refreshed_ltv", ltv_grid)
    dq_vs_fico = _probe_dq("fico", fico_grid)

    out["dq_increases_with_ltv"] = bool(dq_vs_ltv[-1] > dq_vs_ltv[0])
    out["dq_decreases_with_fico"] = bool(dq_vs_fico[-1] < dq_vs_fico[0])

    return out
