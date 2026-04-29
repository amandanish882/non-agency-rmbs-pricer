"""
Stateless feature engineering on a loan-month panel.

All functions take a pre-joined loan-month DataFrame (as produced by
``agency_loader.load_agency_sample`` / parsed ABS-EE output) and return
either a Series aligned to ``df.index`` or a new DataFrame.  We never
mutate inputs in place and we propagate the provenance tag through
``build_feature_frame``.

Expected input columns (subset of ``agency_loader.PANEL_COLUMNS``):
    loan_id, period, wac, ltv, state, loan_age, orig_upb, current_upb, dti

Macro bundle (``MacroBundle``) carries:
    mortgage_rate : pd.Series indexed by date (e.g. ``MORTGAGE30US``)
    hpi_state     : pd.DataFrame with columns ``date, region, hpi``
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Macro bundle
# ---------------------------------------------------------------------------

@dataclass
class MacroBundle:
    """Container of the macro series needed for feature engineering."""

    mortgage_rate: pd.Series
    hpi_state: pd.DataFrame  # columns: date, region, hpi
    treasury_tenors: Optional[pd.DataFrame] = None  # long format


# ---------------------------------------------------------------------------
# Individual features
# ---------------------------------------------------------------------------

def rate_incentive(df: pd.DataFrame, mortgage_rate_series: pd.Series) -> pd.Series:
    """Return WAC minus the prevailing 30Y mortgage rate.

    Positive values are in-the-money (borrower has incentive to refi).
    """
    if "wac" not in df.columns or "period" not in df.columns:
        raise KeyError("rate_incentive requires 'wac' and 'period' columns")
    period = pd.to_datetime(df["period"])
    mkt = _align_to_period(mortgage_rate_series, period)
    return (pd.to_numeric(df["wac"], errors="coerce") - mkt).rename("rate_incentive")


def burnout(df: pd.DataFrame, window: int = 24) -> pd.Series:
    """Cumulative in-the-money months, damped.

    We *do not* have the refi incentive yet as an input, so we derive a
    proxy: count periods per loan where ``wac`` is above its loan-level
    trailing median over ``window`` months.  The result is a damped
    transform ``1 - exp(-count / 12)`` bounded in [0, 1).
    """
    if "loan_id" not in df.columns or "wac" not in df.columns:
        raise KeyError("burnout requires 'loan_id' and 'wac' columns")

    wac = pd.to_numeric(df["wac"], errors="coerce")
    # Rolling median within each loan — sort by period if available to
    # guarantee temporal ordering.
    order_cols = ["loan_id"]
    if "period" in df.columns:
        order_cols.append("period")
    sort_idx = df.sort_values(order_cols).index
    sorted_wac = wac.loc[sort_idx]
    sorted_group = df.loc[sort_idx, "loan_id"]

    roll_med = (
        sorted_wac.groupby(sorted_group, sort=False)
        .transform(lambda s: s.rolling(window, min_periods=1).median())
    )
    itm_flag = (sorted_wac > roll_med).astype(float)
    cum_itm = itm_flag.groupby(sorted_group, sort=False).cumsum()

    damped = 1.0 - np.exp(-cum_itm / 12.0)
    # Return aligned to the original frame order
    return damped.reindex(df.index).rename("burnout")


def refresh_ltv(df: pd.DataFrame, hpi_df: pd.DataFrame) -> pd.Series:
    """Mark-to-market LTV using FHFA state-level HPI.

    ``hpi_df`` must have columns ``date, region, hpi``.  We compute::

        refreshed_ltv = orig_ltv * (hpi_at_orig / hpi_at_period)
                        * (current_upb / orig_upb)

    The second factor amortises the numerator.  Falls back gracefully
    when ``orig_date`` or HPI lookups are missing.
    """
    required = {"period", "state", "ltv", "orig_upb", "current_upb"}
    if not required.issubset(df.columns):
        raise KeyError(f"refresh_ltv requires columns {required}")

    period = pd.to_datetime(df["period"])
    orig_date = pd.to_datetime(df["orig_date"]) if "orig_date" in df.columns else period

    hpi_lookup = _build_hpi_lookup(hpi_df)
    hpi_now = _lookup_hpi(hpi_lookup, df["state"].astype(str), period)
    hpi_orig = _lookup_hpi(hpi_lookup, df["state"].astype(str), orig_date)

    ltv0 = pd.to_numeric(df["ltv"], errors="coerce")
    upb_ratio = pd.to_numeric(df["current_upb"], errors="coerce") / pd.to_numeric(
        df["orig_upb"], errors="coerce"
    ).replace(0, np.nan)
    price_ratio = hpi_orig / hpi_now.replace(0, np.nan)
    refreshed = ltv0 * price_ratio * upb_ratio
    return refreshed.rename("refresh_ltv")


def seasoning(df: pd.DataFrame) -> pd.Series:
    """Loan age in months.

    Prefers the pre-computed ``loan_age`` column; otherwise derives it
    from ``period - orig_date``.
    """
    if "loan_age" in df.columns and df["loan_age"].notna().any():
        return pd.to_numeric(df["loan_age"], errors="coerce").rename("seasoning")

    if "period" not in df.columns or "orig_date" not in df.columns:
        raise KeyError("seasoning needs either 'loan_age' or ('period', 'orig_date')")

    period = pd.to_datetime(df["period"])
    orig = pd.to_datetime(df["orig_date"])
    months = (period.dt.year - orig.dt.year) * 12 + (period.dt.month - orig.dt.month)
    return months.astype(float).rename("seasoning")


def dti(df: pd.DataFrame) -> pd.Series:
    """Debt-to-income ratio at origination, numeric-cast.

    Exposed as a pure function for symmetry with the other features; it
    also enforces a float dtype and clips obvious outliers.
    """
    if "dti" not in df.columns:
        raise KeyError("dti requires a 'dti' column")
    s = pd.to_numeric(df["dti"], errors="coerce").clip(lower=0, upper=80)
    return s.rename("dti")


# ---------------------------------------------------------------------------
# Convenience builder
# ---------------------------------------------------------------------------

def build_feature_frame(
    loan_panel: pd.DataFrame,
    macro_bundle: MacroBundle,
) -> pd.DataFrame:
    """Attach all features to ``loan_panel`` and preserve provenance tag.

    Returns a *new* DataFrame.  Non-feature columns are carried through
    unchanged.
    """
    out = loan_panel.copy()

    out["rate_incentive"] = rate_incentive(out, macro_bundle.mortgage_rate)
    out["burnout"] = burnout(out)
    out["refresh_ltv"] = refresh_ltv(out, macro_bundle.hpi_state)
    out["seasoning"] = seasoning(out)
    out["dti"] = dti(out)

    # Preserve the provenance tag from the input panel
    src = loan_panel.attrs.get("_provenance")
    if src is not None:
        out.attrs["_provenance"] = src
    return out


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _align_to_period(series: pd.Series, period: pd.Series) -> pd.Series:
    """Broadcast a (date -> value) Series onto a per-row ``period`` column.

    Uses ``pd.merge_asof`` with backward search so each row gets the most
    recent observation on/before its period date.
    """
    s = series.copy()
    s.index = pd.to_datetime(s.index).as_unit("ns")

    left = pd.DataFrame({
        "_row": np.arange(len(period)),
        "period": pd.to_datetime(period.values).as_unit("ns"),
    }).sort_values("period")

    right = pd.DataFrame({
        "period": s.index,
        "_value": s.values,
    }).sort_values("period")

    merged = pd.merge_asof(left, right, on="period", direction="backward")
    merged = merged.sort_values("_row")
    return pd.Series(merged["_value"].values, index=period.index, name="mkt_rate")


def _build_hpi_lookup(hpi_df: pd.DataFrame) -> dict[str, pd.Series]:
    """Return mapping ``state -> Series(date -> hpi)`` sorted by date."""
    if not {"date", "region", "hpi"}.issubset(hpi_df.columns):
        raise KeyError("hpi_df must have columns 'date', 'region', 'hpi'")
    out: dict[str, pd.Series] = {}
    for region, grp in hpi_df.groupby("region"):
        s = pd.Series(
            grp["hpi"].values,
            index=pd.to_datetime(grp["date"].values).as_unit("ns"),
            name=region,
        ).sort_index()
        out[str(region)] = s
    return out


def _lookup_hpi(
    lookup: dict[str, pd.Series],
    regions: pd.Series,
    dates: pd.Series,
) -> pd.Series:
    """Per-row HPI lookup with asof semantics; national fallback if missing."""
    national = lookup.get("US")
    out = np.full(len(regions), np.nan, dtype=float)

    frame = pd.DataFrame({
        "_row": np.arange(len(regions)),
        "region": regions.astype(str).values,
        "date": pd.to_datetime(dates.values).as_unit("ns"),
    })
    for region, grp in frame.groupby("region"):
        series = lookup.get(region, national)
        if series is None or series.empty:
            continue
        right = pd.DataFrame({
            "date": pd.to_datetime(series.index).as_unit("ns"),
            "_hpi": series.values,
        }).sort_values("date")
        joined = pd.merge_asof(
            grp.sort_values("date"),
            right,
            on="date",
            direction="backward",
        )
        out[joined["_row"].values] = joined["_hpi"].values
    return pd.Series(out, index=regions.index, name="hpi")
