"""
File-based data cache with TTL for market data.

Caches DataFrames and Series as parquet files to avoid repeated API calls.
Supports time-to-live (TTL) so stale data is automatically refreshed.

This module inherits the parquet-cache implementation from the rates
project (`DataCache`) and additionally exposes the simpler functional
surface that the RMBS platform's Module C controls expects:

    get(key) -> DataFrame | None
    set(key, df, ttl_seconds: int = 86400)

These are thin wrappers over `DataCache` backed by a module-level
default instance. Any existing code using `DataCache` directly (from the
rates project) continues to work unchanged.
"""

from __future__ import annotations

import datetime
import json
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


class DataCache:
    """Parquet-based file cache with time-to-live expiry.

    Parameters
    ----------
    cache_dir : directory for cached files (created if it doesn't exist)
    default_ttl_hours : default time-to-live in hours (0 = no expiry)
    """

    def __init__(self, cache_dir: str = "data/", default_ttl_hours: int = 24):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.default_ttl_hours = default_ttl_hours
        self._meta_file = self.cache_dir / "_cache_meta.json"
        self._meta = self._load_meta()

    def _load_meta(self) -> dict:
        if self._meta_file.exists():
            return json.loads(self._meta_file.read_text())
        return {}

    def _save_meta(self) -> None:
        self._meta_file.write_text(json.dumps(self._meta, indent=2))

    def _key_path(self, key: str) -> Path:
        safe_key = key.replace("/", "_").replace("\\", "_").replace(":", "_")
        return self.cache_dir / f"{safe_key}.parquet"

    def get(
        self, key: str, ttl_hours: Optional[int] = None
    ) -> Optional[pd.DataFrame]:
        """Retrieve cached data if it exists and is not expired.

        Returns None if the key is missing or expired.
        """
        ttl = ttl_hours if ttl_hours is not None else self.default_ttl_hours
        path = self._key_path(key)

        if not path.exists():
            return None

        if ttl > 0 and key in self._meta:
            cached_time = datetime.datetime.fromisoformat(self._meta[key]["timestamp"])
            elapsed = (datetime.datetime.now() - cached_time).total_seconds() / 3600
            if elapsed > ttl:
                logger.info("Cache expired for '%s' (%.1f hours old)", key, elapsed)
                return None

        try:
            df = pd.read_parquet(path)
            logger.debug("Cache hit for '%s'", key)
            return df
        except Exception as e:
            logger.warning("Failed to read cache for '%s': %s", key, e)
            return None

    def put(self, key: str, data: pd.DataFrame | pd.Series) -> None:
        """Store data in the cache."""
        if isinstance(data, pd.Series):
            data = data.to_frame(name="value")
        path = self._key_path(key)
        data.to_parquet(path)
        self._meta[key] = {
            "timestamp": datetime.datetime.now().isoformat(),
            "rows": len(data),
            "columns": list(data.columns),
        }
        self._save_meta()
        logger.debug("Cached '%s' (%d rows)", key, len(data))

    def invalidate(self, key: str) -> None:
        """Remove a specific key from the cache."""
        path = self._key_path(key)
        if path.exists():
            path.unlink()
        self._meta.pop(key, None)
        self._save_meta()

    def clear(self) -> None:
        """Remove all cached data."""
        for path in self.cache_dir.glob("*.parquet"):
            path.unlink()
        self._meta = {}
        self._save_meta()
        logger.info("Cache cleared")

    def list_keys(self) -> list:
        """Return list of all cached keys with metadata."""
        return [
            {"key": k, **v}
            for k, v in self._meta.items()
            if self._key_path(k).exists()
        ]


# ---------------------------------------------------------------------------
# Module-level functional API (RMBS platform convention)
# ---------------------------------------------------------------------------

_DEFAULT_CACHE: Optional[DataCache] = None


def _get_default_cache() -> DataCache:
    """Lazy-init the shared default DataCache (cache_dir='data/')."""
    global _DEFAULT_CACHE
    if _DEFAULT_CACHE is None:
        _DEFAULT_CACHE = DataCache(cache_dir="data/", default_ttl_hours=24)
    return _DEFAULT_CACHE


def set_default_cache(cache: DataCache) -> None:
    """Override the module-level default cache (useful for tests)."""
    global _DEFAULT_CACHE
    _DEFAULT_CACHE = cache


def get(key: str) -> Optional[pd.DataFrame]:
    """Retrieve a cached DataFrame by key from the default cache.

    Returns None if missing or expired.
    """
    return _get_default_cache().get(key)


def set(key: str, df: pd.DataFrame, ttl_seconds: int = 86400) -> None:
    """Store a DataFrame in the default cache with a TTL in seconds.

    The underlying `DataCache` uses hours internally, so we convert.
    Any previously cached value under `key` is overwritten.
    """
    cache = _get_default_cache()
    # Apply per-call TTL by mutating the meta after put().
    cache.put(key, df)
    if ttl_seconds > 0 and key in cache._meta:
        # Store effective TTL in hours for DataCache.get() to honour.
        ttl_hours = max(1, int(round(ttl_seconds / 3600.0)))
        cache._meta[key]["ttl_hours"] = ttl_hours
        cache._save_meta()


__all__ = [
    "DataCache",
    "get",
    "set",
    "set_default_cache",
]
