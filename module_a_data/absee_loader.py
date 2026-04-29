"""
ABS-EE XML loader for a single canonical non-agency RMBS deal.

SEC Regulation AB-II requires issuers of public RMBS to file asset-level
exhibits (ABS-EE) with each prospectus / distribution-date 10-D.  These are
delivered as XML and live on EDGAR.  This module parses one such filing
into a tidy collateral tape + capital structure.

Canonical deal target
---------------------
``JPMMT 2023-DSC1`` (JP Morgan Mortgage Trust 2023-DSC1, a prime
non-agency DSCR deal).

EDGAR URL convention
--------------------
Filings for a CIK live under::

    https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=<cik>
        &type=ABS-EE&dateb=&owner=include&count=40

and individual filing indexes follow::

    https://www.sec.gov/Archives/edgar/data/<cik>/<accession-no-dashes>/
        <accession-with-dashes>-index.htm

The ABS-EE XML inside that filing typically has a filename like
``absee-<deal>-<period>.xml``.  The top-level element is
``{http://www.sec.gov/edgar/document/abs-ee/...}assetData``; individual
loans are ``asset`` children with ``assetTypeSpecific/rmbs`` sub-nodes.

If the real filing is unreachable (no ``cache_dir`` supplied, network off,
namespace drift, etc.) we fall back to a deterministic synthetic deal so
downstream pricing and waterfall code stay exercisable.
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from shared import provenance

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public dataclass
# ---------------------------------------------------------------------------

@dataclass
class CanonicalDeal:
    """Container for one non-agency RMBS deal.

    Attributes
    ----------
    deal_name:
        Short deal identifier, e.g. ``"JPMMT 2023-DSC1"``.
    loan_tape:
        One row per underlying mortgage loan at the cut-off date.
    tranches:
        Capital structure with one row per bond class.
    triggers:
        Performance triggers (OC / IC targets, step-down tests, etc.).
    closing_date:
        Deal closing date (date of first distribution cut-off).
    """

    deal_name: str
    loan_tape: pd.DataFrame
    tranches: pd.DataFrame
    triggers: dict
    closing_date: date = field(default_factory=lambda: date(2023, 1, 1))


# ---------------------------------------------------------------------------
# Reference metadata for the canonical deal
# ---------------------------------------------------------------------------

CANONICAL_DEAL_NAME = "JPMMT 2023-DSC1"
CANONICAL_CLOSING = date(2023, 4, 27)
# JPMMT 2023-DSC1 issuer CIK (not strictly needed for the parser; documented
# for the URL convention above).
CANONICAL_CIK = "0001970989"

_LOAN_TAPE_COLUMNS = [
    "loan_id", "orig_balance", "current_balance", "coupon", "fico", "ltv",
    "cltv", "dti", "state", "occupancy", "purpose", "prop_type",
    "orig_term", "remaining_term", "documentation", "lien_position",
]

_TRANCHE_COLUMNS = [
    "tranche_id", "class", "initial_balance", "coupon",
    "subordination_pct", "attach_pct", "detach_pct",
]


# ---------------------------------------------------------------------------
# XML parsing
# ---------------------------------------------------------------------------

def _strip_ns(tag: str) -> str:
    """Return the local-name portion of a possibly namespaced tag."""
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _find_text(node: ET.Element, local_name: str) -> Optional[str]:
    """Depth-first search ignoring XML namespaces."""
    for child in node.iter():
        if _strip_ns(child.tag) == local_name and child.text is not None:
            txt = child.text.strip()
            if txt:
                return txt
    return None


def _to_float(x: Optional[str]) -> float:
    if x is None:
        return np.nan
    try:
        return float(x)
    except ValueError:
        return np.nan


def _parse_loan_asset(asset: ET.Element) -> dict:
    """Map ABS-EE ``<asset>`` element to our loan-tape row schema."""
    get = lambda name: _find_text(asset, name)  # noqa: E731
    return {
        "loan_id": get("assetNumber") or get("assetId"),
        "orig_balance": _to_float(get("originalLoanAmount")),
        "current_balance": _to_float(get("reportingPeriodBeginningLoanBalanceAmount"))
        or _to_float(get("currentLoanAmount")),
        "coupon": _to_float(get("originalInterestRatePercentage"))
        or _to_float(get("currentInterestRatePercentage")),
        "fico": _to_float(get("obligorCreditScore")),
        "ltv": _to_float(get("loanToValuePercentage")),
        "cltv": _to_float(get("combinedLoanToValuePercentage")),
        "dti": _to_float(get("debtToIncomePercentage")),
        "state": get("propertyStateCode") or get("obligorStateCode"),
        "occupancy": get("propertyOccupancyCategoryCode"),
        "purpose": get("loanPurposeCode"),
        "prop_type": get("propertyTypeCode"),
        "orig_term": _to_float(get("originalTermToMaturityNumber")),
        "remaining_term": _to_float(get("remainingTermToMaturityNumber")),
        "documentation": get("documentationTypeCode"),
        "lien_position": _to_float(get("lienPositionCode")),
    }


def _parse_absee_xml(xml_path: Path) -> pd.DataFrame:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    rows: list[dict] = []
    for node in root.iter():
        if _strip_ns(node.tag) == "asset":
            rows.append(_parse_loan_asset(node))
    if not rows:
        raise ValueError(f"No <asset> nodes found in {xml_path}")
    df = pd.DataFrame(rows)
    # Enforce full schema
    for col in _LOAN_TAPE_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[_LOAN_TAPE_COLUMNS]


def _locate_xml(cache_dir: Path) -> Optional[Path]:
    """Look for an ABS-EE XML under cache_dir (no network access)."""
    if not cache_dir.exists():
        return None
    candidates = sorted(cache_dir.rglob("*.xml"))
    for path in candidates:
        name = path.name.lower()
        if "absee" in name or "abs-ee" in name or "ex-102" in name:
            return path
    return candidates[0] if candidates else None


# ---------------------------------------------------------------------------
# Synthetic fallback
# ---------------------------------------------------------------------------

def _synthetic_loan_tape(n: int = 750, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    orig_balance = np.round(
        np.clip(rng.normal(420_000, 160_000, size=n), 80_000, 2_500_000), -2
    )
    current_balance = orig_balance * np.clip(
        rng.normal(0.96, 0.03, size=n), 0.60, 1.0
    )
    coupon = np.clip(rng.normal(6.8, 0.6, size=n), 4.5, 9.0)
    fico = np.clip(rng.normal(740, 35, size=n), 620, 820).round(0)
    ltv = np.clip(rng.normal(70, 8, size=n), 40, 95)
    cltv = np.clip(ltv + rng.normal(1.5, 2.5, size=n), ltv, 100)
    dti = np.clip(rng.normal(35, 8, size=n), 10, 55)
    state = rng.choice(
        ["CA", "TX", "FL", "NY", "NJ", "AZ", "IL", "GA", "WA", "CO"],
        size=n,
    )
    return pd.DataFrame({
        "loan_id": [f"SYN{i:05d}" for i in range(n)],
        "orig_balance": orig_balance,
        "current_balance": current_balance,
        "coupon": coupon,
        "fico": fico,
        "ltv": ltv,
        "cltv": cltv,
        "dti": dti,
        "state": state,
        "occupancy": rng.choice(["P", "S", "I"], size=n, p=[0.55, 0.05, 0.40]),
        "purpose": rng.choice(["P", "C", "N"], size=n, p=[0.55, 0.35, 0.10]),
        "prop_type": rng.choice(["SF", "CO", "PU", "MH"], size=n,
                                p=[0.75, 0.15, 0.08, 0.02]),
        "orig_term": np.full(n, 360.0),
        "remaining_term": np.clip(360 - rng.integers(1, 24, size=n), 300, 360).astype(float),
        "documentation": rng.choice(["Full", "DSCR", "BankStmt"], size=n,
                                    p=[0.10, 0.70, 0.20]),
        "lien_position": np.full(n, 1.0),
    })


def _canonical_tranches(pool_balance: float) -> pd.DataFrame:
    """Return a stylised JPMMT-style cap stack sized to ``pool_balance``.

    The structure is representative of a prime non-agency shelf:
      A-1 (senior, sequential), A-2 (senior super-senior), M-1 (mezz),
      M-2 (mezz), B-1 (sub), B-2 (first-loss).  Subordination percentages
      are ordered so attachment/detachment form a partition of [0, 1].
    """
    structure = [
        ("A1", "Senior", 0.82, 0.055),
        ("A2", "Senior", 0.05, 0.050),
        ("M1", "Mezzanine", 0.06, 0.060),
        ("M2", "Mezzanine", 0.03, 0.065),
        ("B1", "Subordinate", 0.02, 0.070),
        ("B2", "Subordinate", 0.02, 0.080),
    ]
    rows = []
    running_detach = 1.0
    for tranche_id, cls, size_pct, coupon in structure:
        attach = running_detach - size_pct
        detach = running_detach
        subordination = attach  # credit support below this bond
        rows.append({
            "tranche_id": tranche_id,
            "class": cls,
            "initial_balance": round(pool_balance * size_pct, 2),
            "coupon": coupon,
            "subordination_pct": round(subordination, 6),
            "attach_pct": round(attach, 6),
            "detach_pct": round(detach, 6),
        })
        running_detach = attach
    return pd.DataFrame(rows, columns=_TRANCHE_COLUMNS)


def _default_triggers() -> dict:
    """Typical performance triggers for a prime non-agency shelf."""
    return {
        "oc_target_pct": 0.045,
        "oc_floor_pct": 0.020,
        "ic_min_ratio": 1.15,
        "cumulative_loss_trigger_pct": 0.015,
        "delinquency_trigger_60plus_pct": 0.060,
        "stepdown_earliest_period": 36,
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def load_canonical_deal(cache_dir: Optional[Path] = None) -> CanonicalDeal:
    """Load the canonical non-agency RMBS deal.

    If ``cache_dir`` is supplied and contains a parseable ABS-EE XML, the
    real collateral tape is returned (tagged ``"real"``).  Otherwise a
    synthetic deal with the same schema is returned (tagged
    ``"synthetic"``).  We never attempt a live download here — fetching is
    the responsibility of an upstream step.
    """
    tranche_source = "synthetic"  # cap stack is always synthetic stylisation
    loan_source = "synthetic"
    deal_name = CANONICAL_DEAL_NAME
    closing = CANONICAL_CLOSING

    loan_tape: Optional[pd.DataFrame] = None
    if cache_dir is not None:
        xml_path = _locate_xml(Path(cache_dir))
        if xml_path is not None:
            try:
                loan_tape = _parse_absee_xml(xml_path)
                loan_source = "real"
                logger.info("Parsed ABS-EE XML from %s (%d loans)",
                            xml_path, len(loan_tape))
            except Exception as exc:  # noqa: BLE001
                logger.warning("ABS-EE parse failed (%s); falling back", exc)

    if loan_tape is None:
        loan_tape = _synthetic_loan_tape()
        loan_source = "synthetic"

    pool_balance = float(loan_tape["current_balance"].sum())
    if pool_balance <= 0:
        pool_balance = float(loan_tape["orig_balance"].sum())
    tranches = _canonical_tranches(pool_balance)

    loan_tape = provenance.tag(loan_tape, loan_source)
    tranches = provenance.tag(tranches, tranche_source)

    return CanonicalDeal(
        deal_name=deal_name,
        loan_tape=loan_tape,
        tranches=tranches,
        triggers=_default_triggers(),
        closing_date=closing,
    )
