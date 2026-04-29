"""
Monte-Carlo OAS pricer for RMBS tranches.

The pricer orchestrates three co-operating objects:

    * curve       : Builder-A TreasuryCurve (for df / parallel / KR bumps)
    * hw_model    : Builder-A HullWhite1F (short-rate simulator)
    * pool        : Builder-C Pool (projects loan-level cashflows)
    * waterfall   : Builder-C Waterfall (allocates to tranches)

Common-random-numbers (CRN) are generated once per pricer instance.
All subsequent calls - bumps, greeks, OAS solve - reuse the same
rate/HPI/shock buckets so variance of the *difference* is low even
when `n_paths` is small.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import pricing_kernel as _pk  # type: ignore
except ImportError:  # pragma: no cover
    _pk = None


def _resolve_n_paths(default: int) -> int:
    """Auto-reduce path count when RMBS_TEST_MODE is set."""
    if os.environ.get("RMBS_TEST_MODE"):
        try:
            return int(os.environ.get("RMBS_TEST_PATHS", "200"))
        except ValueError:
            return 200
    return default


# ---------------------------------------------------------------------------
# MCPricer
# ---------------------------------------------------------------------------

class MCPricer:
    """Stateful MC pricer with cached common-random-numbers."""

    def __init__(
        self,
        curve: Any,
        hw_model: Any,
        pool: Any,
        waterfall: Any,
        n_paths: int = 2048,
        seed: int = 42,
        horizon_months: int = 360,
        dt: float = 1.0 / 12.0,
    ):
        self.curve = curve
        self.hw_model = hw_model
        self.pool = pool
        self.waterfall = waterfall
        self.n_paths = _resolve_n_paths(n_paths)
        self.seed = int(seed)
        self.horizon_months = int(horizon_months)
        self.dt = float(dt)

        self._rng_state: Optional[np.random.Generator] = None
        self._paths: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None

    # ------------------------------------------------------------------
    def _simulate_paths(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Produce (rate_paths, hpi_paths, prepay_shocks, credit_shocks).

        Shapes:
            rate_paths     : (n_paths, horizon_months)
            hpi_paths      : (n_paths, horizon_months)  -> monthly % changes
            prepay_shocks  : (n_paths, horizon_months)
            credit_shocks  : (n_paths, horizon_months)
        """
        if self._paths is not None:
            return self._paths

        self._rng_state = np.random.default_rng(self.seed)
        rng = self._rng_state
        n, m = self.n_paths, self.horizon_months

        # --- rate paths ---
        rate_paths: Optional[np.ndarray] = None
        if self.hw_model is not None and hasattr(self.hw_model, "simulate"):
            try:
                rate_paths = np.asarray(
                    self.hw_model.simulate(
                        n_paths=n, n_steps=m, dt=self.dt,
                        seed=self.seed, antithetic=True,
                    ),
                    dtype=float,
                )
                if rate_paths.ndim == 2 and rate_paths.shape != (n, m):
                    # handle (n_steps+1, n_paths) convention
                    if rate_paths.shape == (m + 1, n):
                        rate_paths = rate_paths.T[:, 1:]
                    elif rate_paths.shape == (n, m + 1):
                        rate_paths = rate_paths[:, 1:]
            except Exception:
                rate_paths = None

        if rate_paths is None:
            # fallback: simple AR(1) short-rate around curve short end
            try:
                r0 = float(self.curve.df(self.dt))
                r0 = max(-np.log(r0) / self.dt, 0.01)
            except Exception:
                r0 = 0.04
            shocks = rng.standard_normal((n, m)) * 0.0025
            rate_paths = r0 + np.cumsum(shocks, axis=1) * 0.1

        # --- hpi paths (monthly pct change) ---
        hpi_paths = rng.normal(loc=0.003, scale=0.01, size=(n, m))
        # --- behavioral shocks ---
        prepay_shocks = rng.standard_normal((n, m))
        credit_shocks = rng.standard_normal((n, m))

        self._paths = (rate_paths, hpi_paths, prepay_shocks, credit_shocks)
        return self._paths

    # ------------------------------------------------------------------
    def _discount_factor(self, rate_path: np.ndarray, oas: float) -> np.ndarray:
        """Pathwise discount factors from a single short-rate path."""
        # integrate short rate: DF[m] = exp(-sum_{k<=m}(r_k + oas) * dt)
        incr = (rate_path + oas) * self.dt
        cum = np.cumsum(incr)
        return np.exp(-cum)

    # ------------------------------------------------------------------
    def price_tranche(self, tranche_id: str, oas_bps: float = 0.0) -> float:
        """Mean discounted cashflow to `tranche_id` across all paths."""
        rate_paths, hpi_paths, prepay_shocks, credit_shocks = self._simulate_paths()
        oas = oas_bps / 10000.0

        pv_total = 0.0
        n = rate_paths.shape[0]
        for p in range(n):
            # Override pool behavioral shocks deterministically per path
            scen = {
                "prepay_multiplier": float(np.exp(0.1 * prepay_shocks[p, 0])),
                "credit_multiplier": float(np.exp(0.1 * credit_shocks[p, 0])),
            }
            cf = self.pool.project_cashflows(
                rate_path=rate_paths[p],
                hpi_path=hpi_paths[p],
                horizon_months=self.horizon_months,
                scenario=scen,
            )
            tranche_cf = self.waterfall.run(cf)
            sub = tranche_cf[tranche_cf["tranche_id"] == tranche_id]
            if sub.empty:
                continue
            months = sub["month"].to_numpy(dtype=int)
            cashflows = (sub["interest_paid"] + sub["principal_paid"]).to_numpy(dtype=float)
            df_path = self._discount_factor(rate_paths[p], oas)
            # guard against horizon mismatch
            idx = np.clip(months, 0, len(df_path) - 1)
            pv_total += float(np.sum(cashflows * df_path[idx]))

        return pv_total / max(n, 1)

    # ------------------------------------------------------------------
    def solve_oas(
        self,
        tranche_id: str,
        target_price: float,
        tol: float = 1e-6,
        lo_bps: float = -500.0,
        hi_bps: float = 500.0,
        max_iter: int = 60,
    ) -> float:
        """Brent-style root-find on price(oas) - target_price."""
        def f(oas_bps: float) -> float:
            return self.price_tranche(tranche_id, oas_bps) - target_price

        try:
            from scipy.optimize import brentq  # type: ignore
            try:
                return float(brentq(f, lo_bps, hi_bps, xtol=tol, maxiter=max_iter))
            except ValueError:
                pass  # signs didn't bracket - fall through to bisection
        except ImportError:
            pass

        # Pure bisection fallback
        flo, fhi = f(lo_bps), f(hi_bps)
        if flo * fhi > 0:
            # no bracket; return the endpoint with smaller abs residual
            return lo_bps if abs(flo) < abs(fhi) else hi_bps
        for _ in range(max_iter):
            mid = 0.5 * (lo_bps + hi_bps)
            fmid = f(mid)
            if abs(fmid) < tol or (hi_bps - lo_bps) < tol:
                return float(mid)
            if flo * fmid < 0:
                hi_bps, fhi = mid, fmid
            else:
                lo_bps, flo = mid, fmid
        return float(0.5 * (lo_bps + hi_bps))

    # ------------------------------------------------------------------
    def reset_paths(self) -> None:
        """Clear cached CRN paths (call after a structural change)."""
        self._paths = None
        self._rng_state = None
