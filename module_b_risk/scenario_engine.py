"""
Scenario engine for RMBS tranche stress testing.

Adapted from the rates-trading variant at
`Rates quoter systematic trading variant/module_b_trading/scenario_engine.py`
but the grid axes here are HPI shock x rate shock x prepay multiplier
instead of parallel / twist / butterfly.

STANDARD_SCENARIOS keys follow the pattern
    "hpi_-20_rate_+100_prepay_0.5"

Grid:
    hpi        : {-20%, -10%, 0%, +10%}
    rate (bps) : {-100, -50, 0, +50, +100}
    prepay_mult: {0.5, 1.0, 1.5}
    -> 4 * 5 * 3 = 60 scenarios.
"""
from __future__ import annotations

import copy
import logging
from typing import Dict, List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

try:
    from shared.provenance import tag as _raw_tag

    def _prov_tag(df: pd.DataFrame, source: str) -> pd.DataFrame:
        # scenario outputs are model-derived stresses -> synthetic.
        return _raw_tag(df, source="synthetic", note=source)
except Exception:  # pragma: no cover
    def _prov_tag(df: pd.DataFrame, source: str) -> pd.DataFrame:
        df.attrs["source"] = source
        return df


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------

_HPI_GRID = (-0.20, -0.10, 0.00, 0.10)
_RATE_GRID_BPS = (-100, -50, 0, 50, 100)
_PREPAY_GRID = (0.5, 1.0, 1.5)


def _scen_key(hpi: float, rate_bps: int, prepay: float) -> str:
    hpi_pct = int(round(hpi * 100))
    sign_rate = f"{rate_bps:+d}"
    return f"hpi_{hpi_pct:+d}_rate_{sign_rate}_prepay_{prepay:.1f}"


def _build_standard_scenarios() -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for hpi in _HPI_GRID:
        for rate_bps in _RATE_GRID_BPS:
            for prepay in _PREPAY_GRID:
                key = _scen_key(hpi, rate_bps, prepay)
                out[key] = {
                    "hpi_shock": float(hpi),
                    "rate_shock_bps": int(rate_bps),
                    "prepay_mult": float(prepay),
                }
    return out


STANDARD_SCENARIOS: Dict[str, dict] = _build_standard_scenarios()


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class ScenarioEngine:
    """Run an MCPricer through the HPI x rate x prepay grid."""

    def __init__(self, pricer):
        self.pricer = pricer
        self._base_curve = getattr(pricer, "curve", None)
        self._base_pool_loan_tape = None
        if getattr(pricer, "pool", None) is not None:
            self._base_pool_loan_tape = pricer.pool.loan_tape.copy()

    # ------------------------------------------------------------------
    def apply_scenario(self, scen: dict):
        """Produce a (bumped_curve, modified_pool) tuple for `scen`.

        The pool is mutated by overriding `prepay_model` wrapper only
        for the duration of the scenario, and the curve is bumped in
        parallel.  Callers should always restore via the context in
        `run_scenario`.
        """
        rate_bps = float(scen.get("rate_shock_bps", 0.0))
        bumped_curve = self._base_curve
        if self._base_curve is not None and hasattr(self._base_curve, "bump_parallel"):
            try:
                bumped_curve = self._base_curve.bump_parallel(rate_bps)
            except Exception:
                bumped_curve = self._base_curve

        modified_pool = self.pricer.pool  # we mutate in place, restore later
        return bumped_curve, modified_pool

    # ------------------------------------------------------------------
    def run_scenario(self, scen: dict, tranches: List[str]) -> pd.DataFrame:
        """Price `tranches` under `scen`.  Returns a one-row DataFrame.

        Three transmission channels are wired:
          * rate_shock_bps : bumps the curve in parallel, re-calibrates the
                             HW model on the bumped curve, and clears the
                             pricer's path cache so paths re-simulate under
                             the new short-rate drift.
          * hpi_shock      : shifts cached HPI paths in level (after
                             populating them if needed), AND wraps the
                             severity model so LGD rises when HPI drops.
          * prepay_mult    : wraps the prepay model with a multiplicative
                             factor on predict_cpr.

        Everything is restored on exit, so the scenario calls are
        side-effect free at the pricer level.
        """
        from module_a_curves.hull_white import HullWhite1F  # local import

        pricer = self.pricer
        orig_curve = pricer.curve
        orig_hw = pricer.hw_model
        orig_paths = pricer._paths
        orig_prepay = getattr(pricer.pool, "prepay_model", None)
        orig_severity = getattr(pricer.pool, "severity_model", None)

        rate_bps = float(scen.get("rate_shock_bps", 0.0))
        hpi_shock = float(scen.get("hpi_shock", 0.0))
        prepay_mult = float(scen.get("prepay_mult", 1.0))

        # ---- 1. rate channel: bump curve, re-cal HW, force re-sim ----
        if rate_bps != 0.0 and orig_curve is not None:
            try:
                bumped_curve = orig_curve.bump_parallel(rate_bps)
                a = getattr(orig_hw, "a", 0.05)
                sigma = getattr(orig_hw, "sigma", 0.008)
                bumped_hw = HullWhite1F.calibrate_to_curve(
                    bumped_curve, a=a, sigma=sigma
                )
                pricer.curve = bumped_curve
                pricer.hw_model = bumped_hw
                pricer._paths = None  # force re-simulate with new drift
            except Exception as exc:  # noqa: BLE001
                logger.warning("rate-shock bump failed: %s", exc)

        # ---- 2. prepay channel: wrap predict_cpr ----
        # Combine the user's prepay_mult with an HPI-driven cash-out
        # refi nudge: upside HPI lifts CPR by ~3pp per +10% HPI move
        # (cash-out refis become attractive as equity grows).
        hpi_prepay_mult = 1.0 + 0.30 * max(hpi_shock, 0.0)
        combined_prepay_mult = prepay_mult * hpi_prepay_mult

        class _PrepayWrap:
            def __init__(self, inner, k):
                self._inner = inner
                self._k = float(k)

            def predict_cpr(self, features):
                if self._inner is None:
                    return np.full(len(features), 0.06 * self._k)
                out = self._inner.predict_cpr(features)
                return np.asarray(out, dtype=float) * self._k

        if combined_prepay_mult != 1.0:
            pricer.pool.prepay_model = _PrepayWrap(orig_prepay, combined_prepay_mult)

        # ---- 3. HPI channel: shift cached HPI paths AND lift severity ----
        # Severity coupling: a -10% HPI shock adds ~5pp to LGD (rough
        # empirical anchor from Qi & Yang 2009 on residential mortgages).
        severity_add = max(-0.5 * hpi_shock, 0.0)  # only downside HPI lifts LGD

        class _SeverityWrap:
            def __init__(self, inner, add):
                self._inner = inner
                self._add = float(add)

            def predict_lgd(self, features):
                if self._inner is None:
                    return np.full(len(features), min(0.30 + self._add, 1.0))
                out = self._inner.predict_lgd(features)
                return np.clip(np.asarray(out, dtype=float) + self._add, 0.0, 1.0)

        if severity_add > 0.0:
            pricer.pool.severity_model = _SeverityWrap(orig_severity, severity_add)

        # Pre-populate paths so the HPI shift below has something to act on.
        if pricer._paths is None:
            pricer._simulate_paths()
        if hpi_shock != 0.0 and pricer._paths is not None:
            rp, hp, pp, cp = pricer._paths
            hp_shifted = hp + hpi_shock / max(pricer.horizon_months, 1)
            pricer._paths = (rp, hp_shifted, pp, cp)

        try:
            prices: Dict[str, float] = {}
            for tid in tranches:
                try:
                    prices[tid] = pricer.price_tranche(tid, oas_bps=0.0)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("scenario %s tranche %s failed: %s", scen, tid, exc)
                    prices[tid] = float("nan")
        finally:
            # restore everything in reverse order
            pricer.curve = orig_curve
            pricer.hw_model = orig_hw
            pricer._paths = orig_paths
            pricer.pool.prepay_model = orig_prepay
            pricer.pool.severity_model = orig_severity

        row = {
            "hpi_shock": scen.get("hpi_shock", 0.0),
            "rate_shock_bps": scen.get("rate_shock_bps", 0),
            "prepay_mult": scen.get("prepay_mult", 1.0),
            **prices,
        }
        return pd.DataFrame([row])

    # ------------------------------------------------------------------
    def run_all(self, tranches: List[str]) -> pd.DataFrame:
        """Run the full 60-point grid.  MultiIndex rows by (hpi, rate, prepay)."""
        rows = []
        for _, scen in STANDARD_SCENARIOS.items():
            df = self.run_scenario(scen, tranches)
            rows.append(df)

        out = pd.concat(rows, ignore_index=True)
        out = out.set_index(["hpi_shock", "rate_shock_bps", "prepay_mult"])
        return _prov_tag(out, source="module_b_risk.scenario_engine.ScenarioEngine.run_all")
