"""
Data provenance tagging and verification.

Every DataFrame flowing through the RMBS OAS platform should carry a
provenance tag recording the origin of its contents (real market data,
sub-sampled real data, or synthetic data).  This supports audit and
model-risk requirements from Module C (Controls).

Usage
-----
    from shared.provenance import tag, require_provenance, check_all, Provenance

    df = tag(df, "real")
    require_provenance(df)  # raises if missing/invalid

    offenders = check_all({"pool": pool_df, "curve": curve_df})
    assert not offenders, f"Missing provenance on: {offenders}"

The provenance tag is stored in ``df.attrs['_provenance']`` as a
``Provenance`` dataclass instance. Other attrs on the input DataFrame
are preserved.
"""

from __future__ import annotations

import dataclasses
import datetime
from enum import Enum
from typing import Dict, List, Optional

import pandas as pd


ATTR_KEY = "_provenance"


class ProvenanceSource(str, Enum):
    """Allowed provenance sources."""

    REAL = "real"
    REAL_SUBSAMPLED = "real_subsampled"
    SYNTHETIC = "synthetic"


# Set of valid string values (for forgiving input validation)
_VALID_SOURCES = {s.value for s in ProvenanceSource}


@dataclasses.dataclass(frozen=True)
class Provenance:
    """Provenance metadata for a DataFrame.

    Attributes
    ----------
    source : one of 'real', 'real_subsampled', 'synthetic'
    tagged_at : ISO-8601 timestamp (UTC) when the tag was applied
    note : optional free-form note
    """

    source: str
    tagged_at: str
    note: Optional[str] = None

    def __post_init__(self) -> None:
        if self.source not in _VALID_SOURCES:
            raise ValueError(
                f"Invalid provenance source '{self.source}'. "
                f"Must be one of {sorted(_VALID_SOURCES)}."
            )


def tag(df: pd.DataFrame, source: str, note: Optional[str] = None) -> pd.DataFrame:
    """Attach a provenance tag to a DataFrame.

    Parameters
    ----------
    df : the DataFrame to tag (returned unchanged other than ``attrs``).
    source : one of 'real', 'real_subsampled', 'synthetic'.
    note : optional free-form description (e.g. "FRED DGS10 pull 2026-04-23").

    Returns
    -------
    pd.DataFrame : the same DataFrame object with ``df.attrs[ATTR_KEY]`` set.
    Preserves any other existing attrs.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"tag() expects a DataFrame, got {type(df).__name__}")
    if source not in _VALID_SOURCES:
        raise ValueError(
            f"Invalid provenance source '{source}'. "
            f"Must be one of {sorted(_VALID_SOURCES)}."
        )

    prov = Provenance(
        source=source,
        tagged_at=datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        note=note,
    )
    # Preserve existing attrs; only set the provenance key.
    df.attrs[ATTR_KEY] = prov
    return df


def require_provenance(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` if the DataFrame has no valid provenance tag.

    Enforces the controls-module requirement that every DataFrame crossing
    a module boundary be tagged.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"require_provenance() expects a DataFrame, got {type(df).__name__}"
        )
    prov = df.attrs.get(ATTR_KEY)
    if prov is None:
        raise ValueError(
            f"DataFrame is missing provenance tag (attrs['{ATTR_KEY}']). "
            f"Call shared.provenance.tag(df, source=...) before passing it "
            f"across module boundaries."
        )
    if not isinstance(prov, Provenance):
        raise ValueError(
            f"DataFrame provenance tag is of wrong type "
            f"({type(prov).__name__}); expected Provenance."
        )
    if prov.source not in _VALID_SOURCES:
        raise ValueError(
            f"DataFrame provenance source '{prov.source}' is invalid. "
            f"Must be one of {sorted(_VALID_SOURCES)}."
        )


def check_all(dfs: Dict[str, pd.DataFrame]) -> List[str]:
    """Audit a dict of DataFrames and return names of those missing a tag.

    Parameters
    ----------
    dfs : mapping of human-readable name -> DataFrame.

    Returns
    -------
    list of names (keys) whose DataFrames are missing or have an invalid
    provenance tag. Empty list means everything is tagged.
    """
    offenders: List[str] = []
    for name, df in dfs.items():
        try:
            require_provenance(df)
        except (ValueError, TypeError):
            offenders.append(name)
    return offenders


__all__ = [
    "Provenance",
    "ProvenanceSource",
    "tag",
    "require_provenance",
    "check_all",
    "ATTR_KEY",
]
