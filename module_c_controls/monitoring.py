"""
Model monitoring and drift detection for Module C (Controls).

Provides:
    - psi(reference, current, n_bins=10): Population Stability Index
    - ks_stat(reference, current): two-sample Kolmogorov-Smirnov
    - drift_report(...): per-feature PSI/KS with RAG flags
    - generate_model_review_doc(...): markdown model-review document

Thresholds (industry convention):
    PSI <= 0.10             GREEN (no material shift)
    0.10 < PSI <= 0.25      AMBER (moderate shift, investigate)
    PSI > 0.25              RED   (significant shift, remediate)
    KS p-value < 0.01       RED overrides (distributional break)
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.stats import ks_2samp
except ImportError:  # pragma: no cover
    ks_2samp = None  # type: ignore


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

PSI_AMBER = 0.10
PSI_RED = 0.25
KS_PVALUE_RED = 0.01

# Small constant to avoid log(0) in PSI computation
_EPS = 1e-6


# ---------------------------------------------------------------------------
# Core statistics
# ---------------------------------------------------------------------------

def psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Population Stability Index between two distributions.

    PSI is defined as
        PSI = sum_i (p_cur_i - p_ref_i) * ln(p_cur_i / p_ref_i)
    where p_ref_i, p_cur_i are the fraction of observations falling in bin i.

    Bin edges are set by the empirical quantiles of the reference
    distribution (equal-frequency binning), which is the standard PSI
    convention. Empty bins are smoothed with ``_EPS`` to keep PSI finite.

    Parameters
    ----------
    reference : 1-D array of reference (baseline) observations.
    current   : 1-D array of current (new) observations.
    n_bins    : number of equal-frequency bins (default 10, i.e. deciles).

    Returns
    -------
    float : PSI value. 0 means identical distributions.
    """
    ref = np.asarray(reference, dtype=float).ravel()
    cur = np.asarray(current, dtype=float).ravel()
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]

    if ref.size == 0 or cur.size == 0:
        return float("nan")

    # Equal-frequency bin edges from the reference distribution.
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref, qs)
    # Collapse duplicate edges (can happen with discrete / low-entropy data).
    edges = np.unique(edges)
    if edges.size < 2:
        return 0.0
    # Widen outermost edges so all current data falls inside.
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    p_ref = ref_counts.astype(float) / max(ref.size, 1)
    p_cur = cur_counts.astype(float) / max(cur.size, 1)

    # Smooth zeros to avoid log(0) / div-by-zero
    p_ref = np.where(p_ref == 0, _EPS, p_ref)
    p_cur = np.where(p_cur == 0, _EPS, p_cur)

    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


def ks_stat(
    reference: np.ndarray,
    current: np.ndarray,
) -> Tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov test.

    Returns
    -------
    (statistic, p_value) : tuple of floats.
    """
    ref = np.asarray(reference, dtype=float).ravel()
    cur = np.asarray(current, dtype=float).ravel()
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]

    if ref.size == 0 or cur.size == 0:
        return (float("nan"), float("nan"))

    if ks_2samp is None:
        raise ImportError(
            "scipy is required for ks_stat; install with `pip install scipy`"
        )

    result = ks_2samp(ref, cur)
    # scipy >=1.5 returns a namedtuple with .statistic / .pvalue
    return (float(result.statistic), float(result.pvalue))


# ---------------------------------------------------------------------------
# Drift report
# ---------------------------------------------------------------------------

def _flag(psi_val: float, ks_pvalue: float) -> str:
    """RAG flag for a single feature."""
    if np.isnan(psi_val) and np.isnan(ks_pvalue):
        return "GREEN"
    if (not np.isnan(psi_val) and psi_val > PSI_RED) or (
        not np.isnan(ks_pvalue) and ks_pvalue < KS_PVALUE_RED
    ):
        return "RED"
    if not np.isnan(psi_val) and psi_val > PSI_AMBER:
        return "AMBER"
    return "GREEN"


def drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_cols: List[str],
    n_bins: int = 10,
) -> pd.DataFrame:
    """Compute a per-feature drift report.

    Parameters
    ----------
    reference_df : baseline population (e.g. training sample).
    current_df   : current population being scored.
    feature_cols : list of columns to evaluate. Columns missing from either
                   frame are reported with NaN statistics.
    n_bins       : PSI bin count.

    Returns
    -------
    DataFrame with columns ['feature', 'psi', 'ks_stat', 'ks_pvalue', 'flag'].
    Sorted so RED rows appear first, then AMBER, then GREEN.
    """
    rows: List[Dict[str, object]] = []
    for col in feature_cols:
        if col not in reference_df.columns or col not in current_df.columns:
            rows.append({
                "feature": col,
                "psi": float("nan"),
                "ks_stat": float("nan"),
                "ks_pvalue": float("nan"),
                "flag": "MISSING",
            })
            continue

        ref_series = pd.to_numeric(reference_df[col], errors="coerce").to_numpy()
        cur_series = pd.to_numeric(current_df[col], errors="coerce").to_numpy()

        psi_val = psi(ref_series, cur_series, n_bins=n_bins)
        try:
            ks_val, ks_p = ks_stat(ref_series, cur_series)
        except ImportError:
            ks_val, ks_p = float("nan"), float("nan")

        rows.append({
            "feature": col,
            "psi": psi_val,
            "ks_stat": ks_val,
            "ks_pvalue": ks_p,
            "flag": _flag(psi_val, ks_p),
        })

    df = pd.DataFrame(rows, columns=["feature", "psi", "ks_stat", "ks_pvalue", "flag"])

    # Sort: RED first, then AMBER, then GREEN/MISSING
    flag_order = {"RED": 0, "AMBER": 1, "MISSING": 2, "GREEN": 3}
    df = df.sort_values(
        by=["flag", "psi"],
        key=lambda s: s.map(flag_order).fillna(99) if s.name == "flag" else -s.fillna(-1),
    ).reset_index(drop=True)

    return df


# ---------------------------------------------------------------------------
# Model review document
# ---------------------------------------------------------------------------

def _render_fit_diagnostics(fit_diagnostics: Dict[str, object]) -> str:
    """Format a dict of fit diagnostics as a markdown key/value table."""
    if not fit_diagnostics:
        return "_No fit diagnostics provided._\n"
    lines = ["| Metric | Value |", "|---|---|"]
    for k, v in fit_diagnostics.items():
        if isinstance(v, float):
            val_s = f"{v:.6g}"
        else:
            val_s = str(v)
        lines.append(f"| `{k}` | {val_s} |")
    return "\n".join(lines) + "\n"


def _render_drift_table(drift_df: pd.DataFrame) -> str:
    """Format a drift_report DataFrame as a markdown table."""
    if drift_df is None or drift_df.empty:
        return "_No drift report provided._\n"
    header = "| Feature | PSI | KS stat | KS p-value | Flag |"
    sep = "|---|---:|---:|---:|:---:|"
    rows = [header, sep]
    for _, r in drift_df.iterrows():
        psi_s = "n/a" if pd.isna(r["psi"]) else f"{r['psi']:.4f}"
        ks_s = "n/a" if pd.isna(r["ks_stat"]) else f"{r['ks_stat']:.4f}"
        p_s = "n/a" if pd.isna(r["ks_pvalue"]) else f"{r['ks_pvalue']:.4f}"
        rows.append(f"| `{r['feature']}` | {psi_s} | {ks_s} | {p_s} | **{r['flag']}** |")
    return "\n".join(rows) + "\n"


def generate_model_review_doc(
    model_name: str,
    fit_diagnostics: Dict[str, object],
    drift_report: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Write a markdown model-review document and return its Path.

    The document follows a simple SR 11-7 / model-risk template:
        1. Model identification
        2. Fit diagnostics
        3. Drift monitoring (PSI/KS table, RAG summary)
        4. Overall status
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # RAG roll-up from the drift report.
    if drift_report is not None and not drift_report.empty:
        counts = drift_report["flag"].value_counts().to_dict()
        n_red = int(counts.get("RED", 0))
        n_amber = int(counts.get("AMBER", 0))
        n_green = int(counts.get("GREEN", 0))
        n_missing = int(counts.get("MISSING", 0))
        overall = "RED" if n_red > 0 else ("AMBER" if n_amber > 0 else "GREEN")
    else:
        n_red = n_amber = n_green = n_missing = 0
        overall = "GREEN"

    now = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"

    md = []
    md.append(f"# Model Review: {model_name}\n")
    md.append(f"_Generated: {now}_\n")
    md.append("## 1. Model Identification\n")
    md.append(f"- **Model name:** `{model_name}`\n")
    md.append(f"- **Review date (UTC):** {now}\n")
    md.append("\n## 2. Fit Diagnostics\n")
    md.append(_render_fit_diagnostics(fit_diagnostics))
    md.append("\n## 3. Input Drift Monitoring\n")
    md.append(
        f"- Features RED: **{n_red}**, AMBER: **{n_amber}**, "
        f"GREEN: **{n_green}**, MISSING: **{n_missing}**\n"
    )
    md.append(
        f"- PSI thresholds: AMBER > {PSI_AMBER:.2f}, RED > {PSI_RED:.2f}. "
        f"KS p-value RED < {KS_PVALUE_RED:.2f}.\n\n"
    )
    md.append(_render_drift_table(drift_report))
    md.append("\n## 4. Overall Status\n")
    md.append(f"**{overall}**\n")
    if overall == "RED":
        md.append(
            "\n> One or more input features have materially shifted "
            "(PSI > 0.25 or KS p < 0.01). Investigate cause and consider "
            "re-fitting or suspending the model.\n"
        )
    elif overall == "AMBER":
        md.append(
            "\n> Moderate drift detected (0.10 < PSI ≤ 0.25). Monitor closely "
            "and schedule a re-fit review.\n"
        )
    else:
        md.append("\n> No material drift detected. Model remains in service.\n")

    out_path.write_text("".join(md))
    return out_path


__all__ = [
    "psi",
    "ks_stat",
    "drift_report",
    "generate_model_review_doc",
    "PSI_AMBER",
    "PSI_RED",
    "KS_PVALUE_RED",
]
