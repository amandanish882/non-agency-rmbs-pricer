"""
Hull-White 1-factor short-rate model.

    dr(t) = (theta(t) - a * r(t)) dt + sigma dW(t)

Analytic theta(t) is calibrated to fit the initial instantaneous forward
curve f(0, t) from a TreasuryCurve (Brigo-Mercurio sec. 3.3.1):

    theta(t) = df/dt (0, t) + a * f(0, t) + sigma^2 / (2a) * (1 - exp(-2 a t))

If a compiled `pricing_kernel` with an `MCEngine` is importable, simulate()
delegates to it; otherwise a pure-NumPy Euler fallback is used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np

from .treasury_curve import TreasuryCurve

try:
    import pricing_kernel  # type: ignore
except ImportError:  # pragma: no cover - Builder D owns the C++ side
    pricing_kernel = None  # type: ignore


# ---------------------------------------------------------------------------
# theta(t) builder
# ---------------------------------------------------------------------------

def _build_theta_spline(
    curve: TreasuryCurve, a: float, sigma: float,
) -> Callable[[float], float]:
    """Return a callable theta(t) consistent with curve's f(0,t).

    Implements the closed-form expression and approximates the derivative
    of the instantaneous forward via a central difference on the curve.
    """
    h = 1.0 / 365.0

    def _f(t: float) -> float:
        t = max(float(t), 1e-6)
        return curve.instantaneous_forward(t, h)

    def theta(t: float) -> float:
        t = max(float(t), 1e-6)
        f_t = _f(t)
        # Central difference for df/dt(0, t).
        f_up = _f(t + h)
        f_dn = _f(max(t - h, 1e-6))
        df_dt = (f_up - f_dn) / (2.0 * h)
        adjustment = (sigma * sigma) / (2.0 * a) * (1.0 - np.exp(-2.0 * a * t))
        return float(df_dt + a * f_t + adjustment)

    return theta


# ---------------------------------------------------------------------------
# HullWhite1F
# ---------------------------------------------------------------------------

@dataclass
class HullWhite1F:
    """Hull-White 1F model with Euler simulation and analytic theta(t)."""

    a: float
    sigma: float
    theta_spline: Callable[[float], float]
    r0: float

    # ---- factories --------------------------------------------------------

    @staticmethod
    def calibrate_to_curve(
        curve: TreasuryCurve, a: float = 0.05, sigma: float = 0.01,
    ) -> "HullWhite1F":
        """Calibrate theta(t) to a given curve's forward surface."""
        theta = _build_theta_spline(curve, a, sigma)
        r0 = float(curve.instantaneous_forward(1.0 / 365.0))
        return HullWhite1F(a=a, sigma=sigma, theta_spline=theta, r0=r0)

    @staticmethod
    def fit_vol_to_atm_swaptions(
        curve: TreasuryCurve,
        atm_vol_quotes: Optional[Dict] = None,
    ) -> "HullWhite1F":
        """Scalar (a, sigma) fit to ATM swaption vols.

        If no quotes are provided we fall back to defaults (a=0.05, sigma=0.008).
        A real fit would minimise SSE between Black-implied HW vols and the
        quoted surface; we leave a stub scalar rescaling hook so the signature
        is stable for downstream callers.
        """
        if not atm_vol_quotes:
            return HullWhite1F.calibrate_to_curve(curve, a=0.05, sigma=0.008)

        # Naive summary: scale sigma proportionally to mean vol vs. a 100bp anchor.
        vols = np.array(list(atm_vol_quotes.values()), dtype=float)
        mean_vol = float(np.mean(vols)) if vols.size else 0.01
        sigma = max(min(mean_vol, 0.05), 1e-4)
        return HullWhite1F.calibrate_to_curve(curve, a=0.05, sigma=sigma)

    # ---- simulation -------------------------------------------------------

    def simulate(
        self,
        n_paths: int,
        n_steps: int,
        dt: float,
        seed: int = 42,
        antithetic: bool = True,
    ) -> np.ndarray:
        """Simulate short-rate paths. Returns shape (n_paths, n_steps + 1)."""
        if pricing_kernel is not None and hasattr(pricing_kernel, "MCEngine"):
            try:
                engine = pricing_kernel.MCEngine(
                    a=self.a,
                    sigma=self.sigma,
                    r0=self.r0,
                    seed=seed,
                    antithetic=bool(antithetic),
                )
                # Sample theta on the time grid and hand to C++ engine.
                times = np.arange(n_steps + 1) * dt
                thetas = np.array([self.theta_spline(t) for t in times], dtype=float)
                return np.asarray(
                    engine.simulate_hw1f(thetas, n_paths, n_steps, dt),
                    dtype=float,
                )
            except Exception:
                # Fall through to NumPy path.
                pass

        return self._simulate_numpy(n_paths, n_steps, dt, seed, antithetic)

    def _simulate_numpy(
        self,
        n_paths: int,
        n_steps: int,
        dt: float,
        seed: int,
        antithetic: bool,
    ) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if antithetic and n_paths >= 2:
            half = n_paths // 2
            z_half = rng.standard_normal(size=(half, n_steps))
            z = np.vstack([z_half, -z_half])
            if z.shape[0] < n_paths:
                extra = rng.standard_normal(size=(n_paths - z.shape[0], n_steps))
                z = np.vstack([z, extra])
        else:
            z = rng.standard_normal(size=(n_paths, n_steps))

        paths = np.empty((n_paths, n_steps + 1), dtype=float)
        paths[:, 0] = self.r0

        sqrt_dt = float(np.sqrt(dt))
        a = self.a
        sigma = self.sigma

        for k in range(n_steps):
            t = k * dt
            theta_k = float(self.theta_spline(t))
            drift = (theta_k - a * paths[:, k]) * dt
            diffusion = sigma * sqrt_dt * z[:, k]
            paths[:, k + 1] = paths[:, k] + drift + diffusion

        return paths

    # ---- path-level helpers ----------------------------------------------

    @staticmethod
    def discount_factor_path(rate_path: np.ndarray, dt: float) -> np.ndarray:
        """Running discount factor along a simulated short-rate path.

        DF[k] = exp(-sum_{j<k} r_j * dt) using a left-endpoint rectangular rule.
        Shape matches the input path (first entry = 1.0).
        """
        r = np.asarray(rate_path, dtype=float)
        integrand = r[..., :-1] * dt
        cumulative = np.cumsum(integrand, axis=-1)
        df = np.empty_like(r)
        df[..., 0] = 1.0
        df[..., 1:] = np.exp(-cumulative)
        return df
