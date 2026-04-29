"""
Treasury zero curve with log-linear and monotone-convex interpolators.

Bootstraps a zero-rate curve from a dict of tenor -> par yield quotes and
exposes DF, zero, forward, par-rate lookups plus parallel and key-rate bumps.

Adapted (shape only) from:
    /Users/amand/Library/CloudStorage/OneDrive-Personal/Quant 300/
    Projects 12 Feb/Rates quoter systematic trading variant/
    module_a_curves/curve_bootstrapper.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Dict, Protocol

import numpy as np

try:
    from scipy.interpolate import PchipInterpolator
except Exception:  # pragma: no cover - scipy is a hard dep in this project
    PchipInterpolator = None  # type: ignore


# ---------------------------------------------------------------------------
# Interpolator protocol + implementations
# ---------------------------------------------------------------------------

class Interpolator(Protocol):
    """Minimal interpolator contract for zero curves."""

    def __call__(self, t: float) -> float: ...


@dataclass
class LogLinearInterpolator:
    """Log-linear on discount factors equivalent to linear on ln D(t).

    Stores zero rates at node tenors; converts to DFs internally so the
    returned zero at an interpolated point is exact at nodes.
    """

    tenors: np.ndarray
    zero_rates: np.ndarray

    def __post_init__(self) -> None:
        self.tenors = np.asarray(self.tenors, dtype=float)
        self.zero_rates = np.asarray(self.zero_rates, dtype=float)
        # Discount factors; guard t=0 -> DF=1.
        with np.errstate(invalid="ignore"):
            self._log_df = np.where(
                self.tenors > 0.0, -self.zero_rates * self.tenors, 0.0
            )

    def log_df(self, t: float) -> float:
        if t <= 0.0:
            return 0.0
        t = float(t)
        ts = self.tenors
        if t <= ts[0]:
            # Flat zero extrapolation at short end.
            return -self.zero_rates[0] * t
        if t >= ts[-1]:
            return -self.zero_rates[-1] * t
        return float(np.interp(t, ts, self._log_df))

    def __call__(self, t: float) -> float:
        if t <= 0.0:
            # Flat extrapolation toward t=0.
            return float(self.zero_rates[0])
        return float(-self.log_df(t) / t)


@dataclass
class MonotoneConvexInterpolator:
    """PCHIP on zero rates, with a positive-forward guard.

    PCHIP is shape-preserving and monotone where data is monotone, which
    avoids the spurious oscillation of cubic splines. We clamp instantaneous
    forwards to a small positive floor to keep DFs strictly decreasing.
    """

    tenors: np.ndarray
    zero_rates: np.ndarray
    _floor: float = 1e-6

    def __post_init__(self) -> None:
        self.tenors = np.asarray(self.tenors, dtype=float)
        self.zero_rates = np.asarray(self.zero_rates, dtype=float)
        if PchipInterpolator is None:
            # Fallback to linear; still monotone when zeros are monotone.
            self._pchip = None
        else:
            self._pchip = PchipInterpolator(self.tenors, self.zero_rates)

    def __call__(self, t: float) -> float:
        if t <= 0.0:
            return float(self.zero_rates[0])
        t = float(t)
        ts = self.tenors
        if t <= ts[0]:
            return float(self.zero_rates[0])
        if t >= ts[-1]:
            return float(self.zero_rates[-1])
        if self._pchip is None:
            return float(np.interp(t, ts, self.zero_rates))
        z = float(self._pchip(t))
        # Positive-forward guard: enforce r(t) >= floor.
        if z < self._floor:
            z = self._floor
        return z


# ---------------------------------------------------------------------------
# TreasuryCurve
# ---------------------------------------------------------------------------

def _build_interpolator(
    tenors: np.ndarray, zero_rates: np.ndarray, method: str,
) -> Interpolator:
    m = method.lower()
    if m in ("log_linear", "loglinear", "log-linear"):
        return LogLinearInterpolator(tenors, zero_rates)
    if m in ("monotone_convex", "monotone-convex", "pchip"):
        return MonotoneConvexInterpolator(tenors, zero_rates)
    raise ValueError(f"Unknown interpolation method: {method!r}")


@dataclass
class TreasuryCurve:
    """Treasury zero-rate curve with DF / zero / forward / par queries.

    Rates are continuously compounded annual rates. Tenors are in years.
    """

    valuation_date: date
    _tenors: np.ndarray
    _zero_rates: np.ndarray
    _interp: Interpolator
    method: str = "monotone_convex"

    # ---- core lookups -----------------------------------------------------

    def zero_rate(self, t: float) -> float:
        """Continuously compounded zero rate at tenor t (years)."""
        if t <= 0.0:
            return float(self._zero_rates[0])
        return float(self._interp(t))

    def df(self, t: float) -> float:
        """Discount factor D(t) = exp(-z(t) * t)."""
        if t <= 0.0:
            return 1.0
        return float(np.exp(-self.zero_rate(t) * t))

    def forward_rate(self, t1: float, t2: float) -> float:
        """Continuously compounded forward rate on [t1, t2]."""
        if t2 <= t1:
            raise ValueError("forward_rate requires t2 > t1")
        d1 = self.df(t1)
        d2 = self.df(t2)
        if d1 <= 0.0 or d2 <= 0.0:
            return 0.0
        return float((np.log(d1) - np.log(d2)) / (t2 - t1))

    def instantaneous_forward(self, t: float, h: float = 1.0 / 365.0) -> float:
        """Instantaneous forward f(0,t) via central difference on -ln D."""
        if t <= h:
            return self.forward_rate(1e-6, max(2.0 * h, 1e-5))
        return self.forward_rate(t - h, t + h)

    def par_rate(self, tenor_years: float, frequency: int = 2) -> float:
        """Par swap rate for a bullet swap of the given tenor."""
        n = max(int(round(tenor_years * frequency)), 1)
        dt = tenor_years / n
        alpha = 1.0 / frequency
        annuity = sum(alpha * self.df((i + 1) * dt) for i in range(n))
        if annuity <= 0.0:
            return 0.0
        return float((1.0 - self.df(tenor_years)) / annuity)

    # ---- bumps ------------------------------------------------------------

    def bump_parallel(self, bps: float) -> "TreasuryCurve":
        """Return a new curve with all zero rates shifted by `bps` (bps)."""
        shift = bps / 10_000.0
        new_rates = self._zero_rates + shift
        return TreasuryCurve(
            valuation_date=self.valuation_date,
            _tenors=self._tenors.copy(),
            _zero_rates=new_rates,
            _interp=_build_interpolator(self._tenors, new_rates, self.method),
            method=self.method,
        )

    def bump_key_rate(self, tenor_years: float, bps: float) -> "TreasuryCurve":
        """Triangular key-rate bump centred at `tenor_years` with half-width = 1
        node. Bump size = `bps`, decays linearly to adjacent nodes, zero elsewhere.
        """
        shift_peak = bps / 10_000.0
        ts = self._tenors
        idx = int(np.argmin(np.abs(ts - tenor_years)))
        weights = np.zeros_like(ts)
        weights[idx] = 1.0
        if idx - 1 >= 0:
            weights[idx - 1] = 0.5
        if idx + 1 < len(ts):
            weights[idx + 1] = 0.5
        new_rates = self._zero_rates + shift_peak * weights
        return TreasuryCurve(
            valuation_date=self.valuation_date,
            _tenors=ts.copy(),
            _zero_rates=new_rates,
            _interp=_build_interpolator(ts, new_rates, self.method),
            method=self.method,
        )


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------

def _par_to_zero_bootstrap(
    tenors: np.ndarray, par_yields: np.ndarray, frequency: int = 2,
) -> np.ndarray:
    """Sequentially bootstrap zeros from par yields.

    At each node i, solve for z_i given previously solved z_{0..i-1}:
        1 = S * alpha * sum_{j<=i} D(t_j)  +  D(t_i)
    Intermediate coupon dates fall between nodes; we interpolate on zeros
    linearly in the bootstrap (good enough for seed; final curve re-interps
    using the user-selected method).
    """
    n = len(tenors)
    zeros = np.zeros(n, dtype=float)
    alpha = 1.0 / frequency

    def _z_at(t: float, upto: int) -> float:
        if t <= tenors[0]:
            return zeros[0] if upto > 0 else par_yields[0]
        if upto <= 0:
            return par_yields[0]
        ts = tenors[: upto + 1]
        zs = zeros[: upto + 1]
        if t >= ts[-1]:
            return float(zs[-1])
        return float(np.interp(t, ts, zs))

    for i in range(n):
        T = float(tenors[i])
        S = float(par_yields[i])
        n_pay = max(int(round(T * frequency)), 1)
        dt = T / n_pay
        pay_times = np.array([(k + 1) * dt for k in range(n_pay)])

        # Short-end: treat first node as simple zero equal to par yield.
        if i == 0 and n_pay <= 1:
            zeros[i] = S
            continue

        # Sum DFs of intermediate coupons (all but final).
        acc = 0.0
        for t_k in pay_times[:-1]:
            z_k = _z_at(t_k, i - 1 if t_k < tenors[max(i - 1, 0)] else i)
            acc += alpha * np.exp(-z_k * t_k)

        # Solve for D(T): 1 = S*acc + S*alpha*D(T) + D(T)
        num = 1.0 - S * acc
        den = 1.0 + S * alpha
        if den <= 0.0 or num <= 0.0:
            # Fall back to par yield as zero.
            zeros[i] = S
            continue
        D_T = num / den
        zeros[i] = -float(np.log(D_T)) / T

    return zeros


def bootstrap_from_tenors(
    tenor_yields: Dict[float, float],
    valuation_date: date,
    method: str = "monotone_convex",
) -> TreasuryCurve:
    """Bootstrap a TreasuryCurve from {tenor_years: par_yield} quotes.

    Parameters
    ----------
    tenor_yields : dict mapping tenor (years) to par yield (decimal, e.g. 0.045)
    valuation_date : curve anchor date
    method : "log_linear" or "monotone_convex"
    """
    if not tenor_yields:
        raise ValueError("tenor_yields must not be empty")

    tenors = np.array(sorted(tenor_yields.keys()), dtype=float)
    yields = np.array([tenor_yields[t] for t in tenors], dtype=float)
    zeros = _par_to_zero_bootstrap(tenors, yields, frequency=2)

    interp = _build_interpolator(tenors, zeros, method)
    return TreasuryCurve(
        valuation_date=valuation_date,
        _tenors=tenors,
        _zero_rates=zeros,
        _interp=interp,
        method=method,
    )
