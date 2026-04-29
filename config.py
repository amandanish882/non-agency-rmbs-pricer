"""
RMBS OAS Platform — project-level configuration.

Keeps all runtime knobs (paths, env-var-backed API keys, budgets) in one
place. Nothing in this file is secret; real keys come from the environment.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

CACHE_DIR = DATA_DIR / "cache"
CACHE_DIR.mkdir(exist_ok=True)

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# External data credentials (read-only; environment-backed)
# ---------------------------------------------------------------------------
# FRED — public, rate-limited. Register at https://fred.stlouisfed.org/
FRED_API_KEY: str | None = os.environ.get("FRED_API_KEY")

# Optional local roots for bulk public datasets. When unset, loaders fall
# back to a deterministic synthetic panel for the demo.
AGENCY_DATA_ROOT: str | None = os.environ.get("AGENCY_DATA_ROOT")
ABSEE_CACHE_DIR: Path = Path(
    os.environ.get("ABSEE_CACHE_DIR", str(CACHE_DIR / "absee"))
)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
DEFAULT_VALUATION_DATE = "2024-12-31"
DEFAULT_CACHE_TTL_HOURS = 24
BUMP_SIZE_BPS = 1  # basis-point bump for key-rate risk


# ---------------------------------------------------------------------------
# Runtime switches (also honored by mc_pricer and run_full_demo)
# ---------------------------------------------------------------------------
TEST_MODE: bool = os.environ.get("RMBS_TEST_MODE") == "1"
TEST_PATHS: int = int(os.environ.get("RMBS_TEST_PATHS", "200"))
SECTION_BUDGET_SECONDS: float = float(os.environ.get("RMBS_SECTION_BUDGET_S", "180.0"))


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(name)s %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
