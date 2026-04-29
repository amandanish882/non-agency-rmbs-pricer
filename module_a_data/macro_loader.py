"""
Macro loaders: Treasury tenors + mortgage rate from FRED, HPI from FHFA.

All three public entry points return provenance-tagged DataFrames/Series
and cache via ``shared.db``.  When ``fredapi`` / network access is
unavailable we synthesise plausible time series so the rest of the
platform keeps running.

FRED series used
----------------
    DGS1MO, DGS3MO, DGS6MO, DGS1, DGS2, DGS5, DGS10, DGS30  (Treasuries)
    MORTGAGE30US                                              (30Y FRM rate)

FHFA HPI
--------
    https://www.fhfa.gov/DataTools/Downloads/Pages/House-Price-Index.aspx

We use the national quarterly purchase-only index plus state-level
purchase-only indexes.  The public CSV endpoints are stable but rate-
limited; callers should cache aggressively via ``shared.db``.
"""

from __future__ import annotations

import logging
import os
from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from shared import db, provenance

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TREASURY_SERIES: dict[str, int] = {
    "DGS1MO": 1,
    "DGS3MO": 3,
    "DGS6MO": 6,
    "DGS1": 12,
    "DGS2": 24,
    "DGS5": 60,
    "DGS10": 120,
    "DGS30": 360,
}

MORTGAGE_SERIES = "MORTGAGE30US"

FHFA_NATIONAL_URL = (
    "https://www.fhfa.gov/sites/default/files/2023-12/"
    "HPI_PO_monthly_hist.csv"
)
FHFA_STATE_URL = (
    "https://www.fhfa.gov/sites/default/files/2023-12/"
    "HPI_PO_state.csv"
)


# ---------------------------------------------------------------------------
# FRED helper
# ---------------------------------------------------------------------------

def _get_fred_client():
    """Return a ``fredapi.Fred`` client or ``None`` if unavailable."""
    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        return None
    try:
        from fredapi import Fred  # type: ignore
        return Fred(api_key=api_key)
    except Exception as exc:  # noqa: BLE001
        logger.debug("fredapi unavailable: %s", exc)
        return None


def _fetch_fred_series(series_id: str, start: date, end: date) -> Optional[pd.Series]:
    client = _get_fred_client()
    if client is None:
        return None
    try:
        s = client.get_series(
            series_id,
            observation_start=start.isoformat(),
            observation_end=end.isoformat(),
        )
        s = s.dropna()
        s.name = series_id
        return s
    except Exception as exc:  # noqa: BLE001
        logger.debug("FRED fetch for %s failed: %s", series_id, exc)
        return None


# ---------------------------------------------------------------------------
# Synthetic generators
# ---------------------------------------------------------------------------

def _business_day_index(start: date, end: date) -> pd.DatetimeIndex:
    return pd.bdate_range(start=pd.Timestamp(start), end=pd.Timestamp(end))


def _synthetic_treasury(start: date, end: date) -> pd.DataFrame:
    """Plausible upward-sloping curve with mild time variation."""
    rng = np.random.default_rng(20250101)
    idx = _business_day_index(start, end)
    base_level = 3.5 + 0.5 * np.sin(np.linspace(0, 3 * np.pi, len(idx)))
    rows = []
    for label, months in TREASURY_SERIES.items():
        # Simple Nelson-Siegel-ish slope: higher tenors sit higher.
        slope = 0.25 * np.log1p(months / 12.0)
        noise = rng.normal(0, 0.03, size=len(idx))
        series = base_level + slope + noise
        rows.append(pd.DataFrame({
            "date": idx,
            "tenor_months": months,
            "yield": series,
        }))
    return pd.concat(rows, ignore_index=True)


def _synthetic_mortgage_rate(start: date, end: date) -> pd.Series:
    rng = np.random.default_rng(4242)
    idx = pd.date_range(start=pd.Timestamp(start), end=pd.Timestamp(end), freq="W-THU")
    vals = 6.5 + 0.4 * np.sin(np.linspace(0, 4 * np.pi, len(idx))) \
        + rng.normal(0, 0.05, size=len(idx))
    return pd.Series(vals, index=idx, name="MORTGAGE30US")


def _synthetic_hpi(start: date, end: date, level: str) -> pd.DataFrame:
    """Monthly HPI index with ~3% annualised drift."""
    idx = pd.date_range(start=pd.Timestamp(start), end=pd.Timestamp(end), freq="MS")
    base = 200.0
    drift = np.linspace(0, 0.03 * len(idx) / 12.0, len(idx))
    if level == "national":
        vals = base * (1 + drift)
        return pd.DataFrame({"date": idx, "region": "US", "hpi": vals})
    # state level: replicate the national pattern with per-state multipliers
    states = [
        "CA", "TX", "FL", "NY", "PA", "IL", "OH", "GA", "NC", "MI",
        "NJ", "VA", "WA", "AZ", "MA", "IN", "TN", "MO", "MD", "WI",
    ]
    rng = np.random.default_rng(99)
    rows = []
    for st in states:
        mult = 1.0 + rng.normal(0, 0.15)
        st_drift = drift * rng.uniform(0.7, 1.3)
        vals = base * mult * (1 + st_drift)
        rows.append(pd.DataFrame({"date": idx, "region": st, "hpi": vals}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def load_treasury_tenors(start: date, end: date) -> pd.DataFrame:
    """Long-format Treasury yield panel.

    Columns: ``date, tenor_months, yield``.
    """
    key = f"ust_tenors_{start.isoformat()}_{end.isoformat()}"
    cached = _safe_cache_get(key)
    if cached is not None:
        return cached

    frames: list[pd.DataFrame] = []
    all_real = True
    for series_id, months in TREASURY_SERIES.items():
        s = _fetch_fred_series(series_id, start, end)
        if s is None or s.empty:
            all_real = False
            continue
        frames.append(pd.DataFrame({
            "date": s.index,
            "tenor_months": months,
            "yield": s.values,
        }))

    if not frames:
        df = _synthetic_treasury(start, end)
        df = provenance.tag(df, "synthetic")
        _safe_cache_set(key, df)
        return df

    df = pd.concat(frames, ignore_index=True).sort_values(["date", "tenor_months"])
    df = df.reset_index(drop=True)
    df = provenance.tag(df, "real" if all_real else "real_subsampled")
    _safe_cache_set(key, df)
    return df


def load_mortgage_rate(start: date, end: date) -> pd.Series:
    """Weekly Freddie Mac PMMS 30Y fixed mortgage rate (``MORTGAGE30US``)."""
    key = f"mortgage30_{start.isoformat()}_{end.isoformat()}"
    cached = _safe_cache_get(key)
    if cached is not None:
        # Cache returns DataFrame with a single column — convert back.
        return _df_to_series(cached, name="MORTGAGE30US")

    s = _fetch_fred_series(MORTGAGE_SERIES, start, end)
    if s is None or s.empty:
        s = _synthetic_mortgage_rate(start, end)
        source = "synthetic"
    else:
        source = "real"

    frame = s.to_frame(name="MORTGAGE30US")
    frame.index.name = "date"
    frame = provenance.tag(frame, source)
    _safe_cache_set(key, frame)
    return _df_to_series(frame, name="MORTGAGE30US")


def load_fhfa_hpi(start: date, end: date, level: str = "national") -> pd.DataFrame:
    """FHFA House Price Index.

    Parameters
    ----------
    level:
        ``"national"`` (single series, region=="US") or ``"state"``
        (one row per state per date).
    """
    if level not in ("national", "state"):
        raise ValueError(f"level must be 'national' or 'state', got {level!r}")
    key = f"fhfa_hpi_{level}_{start.isoformat()}_{end.isoformat()}"
    cached = _safe_cache_get(key)
    if cached is not None:
        return cached

    df = _fetch_fhfa(level)
    if df is None:
        df = _synthetic_hpi(start, end, level)
        source = "synthetic"
    else:
        df = df[(df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))]
        df = df.reset_index(drop=True)
        source = "real"
        if df.empty:
            df = _synthetic_hpi(start, end, level)
            source = "synthetic"

    df = provenance.tag(df, source)
    _safe_cache_set(key, df)
    return df


# ---------------------------------------------------------------------------
# FHFA fetcher
# ---------------------------------------------------------------------------

def _fetch_fhfa(level: str) -> Optional[pd.DataFrame]:
    """Download the FHFA HPI CSV.  Returns ``None`` on any failure."""
    try:
        import requests  # type: ignore
    except Exception:  # noqa: BLE001
        return None

    url = FHFA_NATIONAL_URL if level == "national" else FHFA_STATE_URL
    try:
        resp = requests.get(url, timeout=30, headers={
            "User-Agent": "rmbs-oas-platform/1.0 (public data loader)",
        })
        resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        logger.debug("FHFA fetch failed: %s", exc)
        return None

    try:
        from io import StringIO
        raw = pd.read_csv(StringIO(resp.text))
    except Exception as exc:  # noqa: BLE001
        logger.debug("FHFA CSV parse failed: %s", exc)
        return None

    return _normalise_fhfa(raw, level)


def _normalise_fhfa(raw: pd.DataFrame, level: str) -> pd.DataFrame:
    """Best-effort column normalisation across FHFA file variants."""
    cols = {c.lower(): c for c in raw.columns}

    def pick(*candidates: str) -> Optional[str]:
        for cand in candidates:
            if cand in cols:
                return cols[cand]
        return None

    year_col = pick("yr", "year")
    period_col = pick("period", "month", "quarter")
    index_col = pick("index_nsa", "index_sa", "hpi", "index")

    if year_col is None or index_col is None:
        logger.debug("Unrecognised FHFA columns: %s", list(raw.columns))
        return pd.DataFrame(columns=["date", "region", "hpi"])

    year = pd.to_numeric(raw[year_col], errors="coerce")
    if period_col is None:
        month = 1
    else:
        p = pd.to_numeric(raw[period_col], errors="coerce")
        # Quarterly files report 1-4; monthly 1-12.
        if p.max(skipna=True) and p.max(skipna=True) <= 4:
            month = ((p - 1) * 3 + 1).astype("Int64")
        else:
            month = p.astype("Int64")

    df = pd.DataFrame({
        "year": year.astype("Int64"),
        "month": month,
        "hpi": pd.to_numeric(raw[index_col], errors="coerce"),
    }).dropna(subset=["year", "month", "hpi"])

    df["date"] = pd.to_datetime(
        dict(year=df["year"].astype(int),
             month=df["month"].astype(int),
             day=1)
    )

    if level == "state":
        state_col = pick("state", "state_abbr", "place_name")
        df["region"] = raw[state_col].iloc[df.index].values if state_col else "US"
    else:
        df["region"] = "US"

    return df[["date", "region", "hpi"]].sort_values(["region", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Cache + conversion helpers
# ---------------------------------------------------------------------------

def _df_to_series(df: pd.DataFrame, name: str) -> pd.Series:
    col = name if name in df.columns else df.columns[0]
    s = df[col].copy()
    s.name = name
    return s


def _safe_cache_get(key: str):
    try:
        return db.get(key)
    except Exception as exc:  # noqa: BLE001
        logger.debug("shared.db.get unavailable: %s", exc)
        return None


def _safe_cache_set(key: str, df) -> None:
    try:
        db.set(key, df, ttl_seconds=86_400)
    except Exception as exc:  # noqa: BLE001
        logger.debug("shared.db.set unavailable: %s", exc)
