"""
Agency loan-level readers for the RMBS OAS Platform.

Reads Freddie Mac Single-Family Loan-Level data (origination + monthly
performance) and Fannie Mae Single-Family Loan Performance data and returns
a unified loan-month panel.  The canonical use is *training-only*: we build
prepay / credit / severity models on agency data and then price non-agency
structures whose collateral shares similar mechanics.

Download URLs (public, registration required for the raw files):

  Freddie Mac SF Loan-Level
      https://freddiemac.embs.com/FLoan/

  Fannie Mae SF Loan Performance
      https://capitalmarkets.fanniemae.com/credit-risk-transfer/
      single-family-credit-risk-transfer/fannie-mae-single-family-loan-performance-data

Expected on-disk layout (configurable via ``AGENCY_DATA_ROOT`` env var;
defaults to ``<project_root>/data/agency``)::

    <root>/freddie/historical_data_<YYYY>Q<Q>.zip
    <root>/freddie/historical_data_time_<YYYY>Q<Q>.zip
    <root>/fannie/<YYYY>Q<Q>.csv.gz

When files are absent we fall back to a deterministic synthetic panel so
downstream modules remain runnable offline.  The full-demo runtime budget is
3 minutes per module, so the default sample is aggressively subsampled.

Public entry point
------------------
    ``load_agency_sample(vintages, n_loans=500_000, seed=42) -> pd.DataFrame``

The returned frame always carries a provenance tag via
``shared.provenance.tag`` with source in ``{"real", "real_subsampled",
"synthetic"}``.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from shared import db, provenance

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

PANEL_COLUMNS: list[str] = [
    "loan_id",
    "period",
    "agency",
    "orig_date",
    "orig_upb",
    "current_upb",
    "wac",
    "fico",
    "ltv",
    "cltv",
    "dti",
    "state",
    "occupancy",
    "purpose",
    "prop_type",
    "loan_age",
    "delinq_status",
    "zero_bal_code",
]

# Freddie origination columns (pipe-separated, per layout file).  We only
# list the subset we actually consume.
_FREDDIE_ORIG_COLS = [
    "fico", "first_pmt_date", "first_time_hb_flag", "maturity_date", "msa",
    "mi_pct", "num_units", "occupancy", "cltv", "dti", "orig_upb", "ltv",
    "orig_int_rate", "channel", "ppm_flag", "amort_type", "state",
    "prop_type", "zip", "loan_id", "purpose", "orig_term", "num_borrowers",
    "seller", "servicer", "super_conforming", "pre_harp_loan_id",
    "program_ind", "harp_flag", "prop_valuation_method", "io_ind",
]

_FREDDIE_PERF_COLS = [
    "loan_id", "period", "current_upb", "delinq_status", "loan_age",
    "months_to_maturity", "repurchase_flag", "modification_flag",
    "zero_bal_code", "zero_bal_date", "current_int_rate", "current_def_upb",
    "ddlpi", "mi_recoveries", "net_sale_proceeds", "non_mi_recoveries",
    "expenses", "legal_costs", "maint_costs", "tax_ins", "misc_expenses",
    "actual_loss", "modification_cost", "step_mod_flag", "def_pmt_mod",
    "ela_ind", "zero_bal_removal_upb", "del_accr_int",
]


# Fannie Mae "static" + "dynamic" split.  Recent layout has ~110 columns;
# we again only keep the ones we need.  The real parser should map by name
# using the Fannie layout file; here we implement a minimal adapter so the
# fallback path is self-contained.
_FANNIE_NEEDED_COLS = {
    "LOAN_ID": "loan_id",
    "ACT_PERIOD": "period",
    "ORIG_DATE": "orig_date",
    "ORIG_UPB": "orig_upb",
    "CURRENT_UPB": "current_upb",
    "ORIG_RATE": "wac",
    "CSCORE_B": "fico",
    "OLTV": "ltv",
    "OCLTV": "cltv",
    "DTI": "dti",
    "STATE": "state",
    "OCC_STAT": "occupancy",
    "PURPOSE": "purpose",
    "PROP": "prop_type",
    "LOAN_AGE": "loan_age",
    "DLQ_STATUS": "delinq_status",
    "ZB_CODE": "zero_bal_code",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _data_root() -> Path:
    """Return the configured agency data root (may not exist)."""
    root = os.environ.get("AGENCY_DATA_ROOT")
    if root:
        return Path(root)
    # Default alongside the project
    return Path(__file__).resolve().parents[1] / "data" / "agency"


def _hash_key(vintages: Iterable[int], n_loans: int, seed: int) -> str:
    payload = f"v={sorted(vintages)}|n={n_loans}|s={seed}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()[:10]


def _available_freddie_files(vintages: Iterable[int]) -> list[tuple[Path, Path]]:
    root = _data_root() / "freddie"
    pairs: list[tuple[Path, Path]] = []
    if not root.exists():
        return pairs
    for yr in sorted(set(vintages)):
        for q in (1, 2, 3, 4):
            orig = root / f"historical_data_{yr}Q{q}.zip"
            perf = root / f"historical_data_time_{yr}Q{q}.zip"
            if orig.exists() and perf.exists():
                pairs.append((orig, perf))
    return pairs


def _available_fannie_files(vintages: Iterable[int]) -> list[Path]:
    root = _data_root() / "fannie"
    out: list[Path] = []
    if not root.exists():
        return out
    for yr in sorted(set(vintages)):
        for q in (1, 2, 3, 4):
            p = root / f"{yr}Q{q}.csv.gz"
            if p.exists():
                out.append(p)
    return out


# ---------------------------------------------------------------------------
# Readers (real)
# ---------------------------------------------------------------------------

def _read_freddie_pair(
    orig_path: Path,
    perf_path: Path,
    n_loans: int,
    seed: int,
) -> pd.DataFrame:
    """Read a single Freddie vintage (origination + performance) and join.

    We deliberately subsample loan_ids *before* reading the (much larger)
    performance file so memory stays bounded.  Both files are pipe-delimited
    with no header.
    """
    orig = pd.read_csv(
        orig_path,
        sep="|",
        header=None,
        names=_FREDDIE_ORIG_COLS,
        dtype={"loan_id": str, "state": str, "zip": str},
        compression="infer",
        low_memory=False,
    )

    rng = np.random.default_rng(seed)
    if len(orig) > n_loans:
        idx = rng.choice(len(orig), size=n_loans, replace=False)
        orig = orig.iloc[idx].copy()
    keep_ids = set(orig["loan_id"].astype(str))

    perf_iter = pd.read_csv(
        perf_path,
        sep="|",
        header=None,
        names=_FREDDIE_PERF_COLS,
        dtype={"loan_id": str, "period": str},
        compression="infer",
        chunksize=500_000,
        low_memory=False,
    )
    perf_parts = []
    for chunk in perf_iter:
        mask = chunk["loan_id"].astype(str).isin(keep_ids)
        if mask.any():
            perf_parts.append(chunk.loc[mask])
    perf = (
        pd.concat(perf_parts, ignore_index=True)
        if perf_parts
        else pd.DataFrame(columns=_FREDDIE_PERF_COLS)
    )

    merged = perf.merge(
        orig[[
            "loan_id", "fico", "ltv", "cltv", "dti", "state", "occupancy",
            "purpose", "prop_type", "orig_upb", "orig_int_rate",
            "first_pmt_date",
        ]],
        on="loan_id",
        how="left",
    )

    out = pd.DataFrame({
        "loan_id": merged["loan_id"].astype(str),
        "period": pd.to_datetime(merged["period"], format="%Y%m", errors="coerce"),
        "agency": "FRE",
        "orig_date": pd.to_datetime(
            merged["first_pmt_date"], format="%Y%m", errors="coerce"
        ),
        "orig_upb": pd.to_numeric(merged["orig_upb"], errors="coerce"),
        "current_upb": pd.to_numeric(merged["current_upb"], errors="coerce"),
        "wac": pd.to_numeric(merged["orig_int_rate"], errors="coerce"),
        "fico": pd.to_numeric(merged["fico"], errors="coerce"),
        "ltv": pd.to_numeric(merged["ltv"], errors="coerce"),
        "cltv": pd.to_numeric(merged["cltv"], errors="coerce"),
        "dti": pd.to_numeric(merged["dti"], errors="coerce"),
        "state": merged["state"].astype(str),
        "occupancy": merged["occupancy"].astype(str),
        "purpose": merged["purpose"].astype(str),
        "prop_type": merged["prop_type"].astype(str),
        "loan_age": pd.to_numeric(merged["loan_age"], errors="coerce"),
        "delinq_status": merged["delinq_status"].astype(str),
        "zero_bal_code": merged["zero_bal_code"].astype(str),
    })
    return out[PANEL_COLUMNS]


def _read_fannie_file(path: Path, n_loans: int, seed: int) -> pd.DataFrame:
    """Read one Fannie quarterly performance file.

    The Fannie file is monthly long-format already; we subsample at the
    loan-id level to keep memory bounded.
    """
    df = pd.read_csv(
        path,
        sep="|",
        low_memory=False,
        dtype={"LOAN_ID": str, "STATE": str},
    )
    # Subset to the columns we know about; missing columns become NaN.
    keep = [c for c in _FANNIE_NEEDED_COLS if c in df.columns]
    df = df[keep].rename(columns={k: _FANNIE_NEEDED_COLS[k] for k in keep})

    rng = np.random.default_rng(seed)
    unique_ids = df["loan_id"].unique()
    if len(unique_ids) > n_loans:
        sampled = rng.choice(unique_ids, size=n_loans, replace=False)
        df = df[df["loan_id"].isin(sampled)].copy()

    df["agency"] = "FNM"
    df["period"] = pd.to_datetime(df.get("period"), format="%m%Y", errors="coerce")
    df["orig_date"] = pd.to_datetime(
        df.get("orig_date"), format="%m/%Y", errors="coerce"
    )
    # Fill any schema gaps
    for col in PANEL_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[PANEL_COLUMNS]


# ---------------------------------------------------------------------------
# Synthetic fallback
# ---------------------------------------------------------------------------

_US_STATES = np.array([
    "CA", "TX", "FL", "NY", "PA", "IL", "OH", "GA", "NC", "MI",
    "NJ", "VA", "WA", "AZ", "MA", "IN", "TN", "MO", "MD", "WI",
])

_OCCUPANCY = np.array(["P", "S", "I"])  # primary, second, investment
_PURPOSE = np.array(["P", "C", "N"])    # purchase, cashout, nocash-out refi
_PROP_TYPE = np.array(["SF", "CO", "PU", "MH"])


@dataclass(frozen=True)
class _SynthConfig:
    n_loans: int = 5_000
    n_months: int = 60
    seed: int = 42


def _synthetic_panel(cfg: _SynthConfig, vintages: Iterable[int]) -> pd.DataFrame:
    """Return a deterministic synthetic loan-month panel.

    Distributions are plausible but *not* calibrated to any real vintage —
    they exist so the rest of the platform has shape-correct data to chew on.
    """
    rng = np.random.default_rng(cfg.seed)
    vintages = sorted(set(vintages)) or [2020]

    loan_id = np.arange(1, cfg.n_loans + 1).astype(str)
    # FICO skew toward 720 with tails in [620, 820]
    fico = np.clip(rng.normal(loc=735, scale=45, size=cfg.n_loans), 620, 820)
    ltv = np.clip(rng.normal(loc=78, scale=10, size=cfg.n_loans), 50, 100)
    cltv = np.clip(ltv + rng.normal(loc=2, scale=4, size=cfg.n_loans), ltv, 105)
    dti = np.clip(rng.normal(loc=34, scale=8, size=cfg.n_loans), 5, 60)
    wac = np.clip(rng.normal(loc=4.5, scale=0.8, size=cfg.n_loans), 3.0, 7.0)
    orig_upb = np.round(
        np.clip(rng.normal(loc=285_000, scale=110_000, size=cfg.n_loans),
                60_000, 1_250_000),
        -2,
    )
    state = rng.choice(_US_STATES, size=cfg.n_loans)
    occupancy = rng.choice(_OCCUPANCY, size=cfg.n_loans, p=[0.88, 0.05, 0.07])
    purpose = rng.choice(_PURPOSE, size=cfg.n_loans, p=[0.55, 0.15, 0.30])
    prop_type = rng.choice(_PROP_TYPE, size=cfg.n_loans, p=[0.82, 0.08, 0.08, 0.02])
    agency = rng.choice(["FRE", "FNM"], size=cfg.n_loans, p=[0.5, 0.5])
    orig_year = rng.choice(vintages, size=cfg.n_loans)
    orig_month = rng.integers(1, 13, size=cfg.n_loans)
    orig_date = pd.to_datetime(
        {"year": orig_year, "month": orig_month, "day": 1}
    )

    # Build the long panel by tiling loans across n_months of observations.
    ages = np.arange(cfg.n_months)
    repeat = np.repeat(np.arange(cfg.n_loans), cfg.n_months)
    age_grid = np.tile(ages, cfg.n_loans)

    periods = orig_date.values[repeat] + np.array(
        [np.timedelta64(30 * int(a), "D") for a in age_grid]
    )

    # Current UPB approx: linear amortization + small noise
    amort = 1.0 - age_grid / (30 * 12)
    current_upb = np.clip(orig_upb[repeat] * np.clip(amort, 0.2, 1.0), 0, None)

    # Delinquency: mostly current (0), with a thin tail.
    delinq = rng.choice(
        ["0", "1", "2", "3", "6"],
        size=len(repeat),
        p=[0.955, 0.03, 0.008, 0.005, 0.002],
    )
    # Zero-balance codes sparsely populate after month 6
    zb = np.full(len(repeat), "", dtype=object)
    zb_trigger = (age_grid > 6) & (rng.random(len(repeat)) < 0.002)
    zb[zb_trigger] = rng.choice(["01", "03", "06", "09"], size=zb_trigger.sum())

    panel = pd.DataFrame({
        "loan_id": loan_id[repeat],
        "period": pd.to_datetime(periods).to_period("M").to_timestamp(),
        "agency": agency[repeat],
        "orig_date": orig_date.values[repeat],
        "orig_upb": orig_upb[repeat],
        "current_upb": current_upb,
        "wac": wac[repeat],
        "fico": fico[repeat],
        "ltv": ltv[repeat],
        "cltv": cltv[repeat],
        "dti": dti[repeat],
        "state": state[repeat],
        "occupancy": occupancy[repeat],
        "purpose": purpose[repeat],
        "prop_type": prop_type[repeat],
        "loan_age": age_grid.astype(float),
        "delinq_status": delinq,
        "zero_bal_code": zb.astype(str),
    })
    return panel[PANEL_COLUMNS]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def load_agency_sample(
    vintages: list[int],
    n_loans: int = 500_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a unified agency loan-month panel.

    Parameters
    ----------
    vintages:
        Origination years to include (e.g., ``[2019, 2020, 2021]``).
    n_loans:
        Target number of unique loans.  Serves as a *per-vintage* cap
        when reading the real files; the synthetic fallback uses a
        much smaller deterministic panel.
    seed:
        RNG seed for subsampling and the synthetic fallback.

    Returns
    -------
    pd.DataFrame
        Columns: see ``PANEL_COLUMNS``.  Provenance tag set to one of
        ``"real" | "real_subsampled" | "synthetic"``.
    """
    key = f"agency_sample_{_hash_key(vintages, n_loans, seed)}"
    cached = _safe_cache_get(key)
    if cached is not None:
        return cached

    freddie_pairs = _available_freddie_files(vintages)
    fannie_files = _available_fannie_files(vintages)

    if not freddie_pairs and not fannie_files:
        logger.info(
            "No agency files found under %s; using synthetic fallback",
            _data_root(),
        )
        panel = _synthetic_panel(_SynthConfig(seed=seed), vintages)
        panel = provenance.tag(panel, "synthetic")
        _safe_cache_set(key, panel)
        return panel

    frames: list[pd.DataFrame] = []
    total_available = 0
    per_source_cap = max(1, n_loans // max(1, len(freddie_pairs) + len(fannie_files)))

    for orig_path, perf_path in freddie_pairs:
        try:
            df = _read_freddie_pair(orig_path, perf_path, per_source_cap, seed)
            total_available += df["loan_id"].nunique()
            frames.append(df)
        except Exception as exc:  # noqa: BLE001 — loader must stay robust
            logger.warning("Freddie read failed for %s: %s", orig_path, exc)

    for fannie_path in fannie_files:
        try:
            df = _read_fannie_file(fannie_path, per_source_cap, seed)
            total_available += df["loan_id"].nunique()
            frames.append(df)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Fannie read failed for %s: %s", fannie_path, exc)

    if not frames:
        panel = _synthetic_panel(_SynthConfig(seed=seed), vintages)
        panel = provenance.tag(panel, "synthetic")
        _safe_cache_set(key, panel)
        return panel

    panel = pd.concat(frames, ignore_index=True)
    source = "real_subsampled" if total_available > n_loans else "real"
    panel = provenance.tag(panel, source)
    _safe_cache_set(key, panel)
    return panel


# ---------------------------------------------------------------------------
# Defensive wrappers around shared.db (interface owned by another builder)
# ---------------------------------------------------------------------------

def _safe_cache_get(key: str) -> Optional[pd.DataFrame]:
    try:
        return db.get(key)
    except Exception as exc:  # noqa: BLE001
        logger.debug("shared.db.get unavailable: %s", exc)
        return None


def _safe_cache_set(key: str, df: pd.DataFrame) -> None:
    try:
        db.set(key, df, ttl_seconds=86_400)
    except Exception as exc:  # noqa: BLE001
        logger.debug("shared.db.set unavailable: %s", exc)
