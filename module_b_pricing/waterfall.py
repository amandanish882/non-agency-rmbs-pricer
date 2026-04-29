"""
RMBS waterfall engine.

Takes the output of `Pool.project_cashflows` and allocates:

    * interest   : top-down by seniority (senior first)
    * principal  : sequential when OC / IC triggers fail,
                   pro-rata by tranche balance when all triggers pass
    * losses     : bottom-up starting from the most subordinate tranche

The reference implementation is pure-python; when the compiled
`pricing_kernel.WaterfallEngine` is importable we delegate the hot
inner loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np
import pandas as pd

try:
    import pricing_kernel as _pk  # type: ignore
except ImportError:  # pragma: no cover
    _pk = None

try:
    from shared.provenance import tag as _raw_tag

    def _prov_tag(df: pd.DataFrame, source: str) -> pd.DataFrame:
        # waterfall output is derived from synthetic pool CFs.
        return _raw_tag(df, source="synthetic", note=source)
except Exception:  # pragma: no cover
    def _prov_tag(df: pd.DataFrame, source: str) -> pd.DataFrame:
        df.attrs["source"] = source
        return df


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class Tranche:
    tranche_id: str
    tranche_class: str           # "A", "M", "B", etc.
    initial_balance: float
    coupon: float                # annualized
    subordination: float = 0.0   # fraction of pool beneath this bond
    attach: float = 0.0          # loss-attach point (fraction of pool)
    detach: float = 1.0          # loss-detach point


@dataclass
class TrancheStructure:
    tranches: List[Tranche]
    triggers: dict = field(default_factory=dict)

    # --- convenience ---------------------------------------------------
    @property
    def total_balance(self) -> float:
        return float(sum(t.initial_balance for t in self.tranches))

    def sorted_by_seniority(self) -> List[Tranche]:
        # Higher subordination = more senior (more credit support below it).
        # Returned list is senior-first, sub-last.
        return sorted(
            self.tranches,
            key=lambda t: (-t.subordination, -t.initial_balance),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def from_canonical_deal(deal: Any) -> TrancheStructure:
    """Convert a Builder-A CanonicalDeal into a TrancheStructure."""
    tranches: List[Tranche] = []
    raw = getattr(deal, "tranches", [])
    for i, t in enumerate(raw):
        if isinstance(t, dict):
            tranches.append(Tranche(
                tranche_id=str(t.get("tranche_id", f"T{i}")),
                tranche_class=str(t.get("class", t.get("tranche_class", "A"))),
                initial_balance=float(t.get("initial_balance", t.get("balance", 0.0))),
                coupon=float(t.get("coupon", 0.0)),
                subordination=float(t.get("subordination", 0.0)),
                attach=float(t.get("attach", 0.0)),
                detach=float(t.get("detach", 1.0)),
            ))
        else:
            tranches.append(Tranche(
                tranche_id=str(getattr(t, "tranche_id", f"T{i}")),
                tranche_class=str(getattr(t, "tranche_class", "A")),
                initial_balance=float(getattr(t, "initial_balance", 0.0)),
                coupon=float(getattr(t, "coupon", 0.0)),
                subordination=float(getattr(t, "subordination", 0.0)),
                attach=float(getattr(t, "attach", 0.0)),
                detach=float(getattr(t, "detach", 1.0)),
            ))
    triggers = getattr(deal, "triggers", {}) or {}
    return TrancheStructure(tranches=tranches, triggers=dict(triggers))


# ---------------------------------------------------------------------------
# Waterfall engine
# ---------------------------------------------------------------------------

class Waterfall:
    """Stateful waterfall engine: holds structure + cached schedules."""

    def __init__(self, structure: TrancheStructure):
        self.structure = structure
        self._kernel_engine = None
        if _pk is not None and hasattr(_pk, "WaterfallEngine"):
            try:
                tranche_params = [
                    {
                        "id": t.tranche_id,
                        "balance": t.initial_balance,
                        "coupon": t.coupon,
                        "subordination": t.subordination,
                        "attach": t.attach,
                        "detach": t.detach,
                    }
                    for t in structure.sorted_by_seniority()
                ]
                self._kernel_engine = _pk.WaterfallEngine(tranche_params, structure.triggers)
            except Exception:
                self._kernel_engine = None

    # ------------------------------------------------------------------
    def run(self, pool_cashflows: pd.DataFrame) -> pd.DataFrame:
        """Allocate pool cashflows across tranches."""
        if self._kernel_engine is not None:
            try:
                out = self._kernel_engine.run(pool_cashflows)
                if isinstance(out, pd.DataFrame):
                    return _prov_tag(out, source="module_b_pricing.waterfall.Waterfall.run[kernel]")
                # dict-of-arrays form
                return _prov_tag(
                    self._from_kernel_output(out, pool_cashflows),
                    source="module_b_pricing.waterfall.Waterfall.run[kernel]",
                )
            except Exception:
                pass  # fall back to python

        return _prov_tag(
            self._run_python(pool_cashflows),
            source="module_b_pricing.waterfall.Waterfall.run[python]",
        )

    # ------------------------------------------------------------------
    def _from_kernel_output(self, out: dict, pool_cf: pd.DataFrame) -> pd.DataFrame:
        """Best-effort coercion of kernel's dict-of-arrays output."""
        rows: List[dict] = []
        months = pool_cf["month"].to_numpy()
        for tid, arr in out.items():
            arr = np.asarray(arr)
            for i, m in enumerate(months[: arr.shape[0]]):
                rows.append({
                    "month": int(m),
                    "tranche_id": tid,
                    "interest_paid": float(arr[i, 0]) if arr.ndim > 1 else 0.0,
                    "principal_paid": float(arr[i, 1]) if arr.ndim > 1 else float(arr[i]),
                    "balance_end": float(arr[i, 2]) if arr.ndim > 1 and arr.shape[1] > 2 else 0.0,
                    "loss_allocated": float(arr[i, 3]) if arr.ndim > 1 and arr.shape[1] > 3 else 0.0,
                })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    def _triggers_passing(self, bal_vec: np.ndarray, cum_loss: float) -> bool:
        """Very small OC / IC check. Structure.triggers keys used:
            oc_threshold (float) : cum_loss / initial_pool <= threshold
            ic_threshold (float) : ignored here (interest-shortfall n/a)
            stepdown_month (int) : month after which pro-rata is allowed
        """
        trig = self.structure.triggers or {}
        init = self.structure.total_balance or 1.0
        oc_ok = True
        if "oc_threshold" in trig:
            oc_ok = (cum_loss / init) <= float(trig["oc_threshold"])
        return bool(oc_ok)

    # ------------------------------------------------------------------
    def _run_python(self, pool_cf: pd.DataFrame) -> pd.DataFrame:
        senior_to_sub = self.structure.sorted_by_seniority()
        sub_to_senior = list(reversed(senior_to_sub))

        balances = np.array([t.initial_balance for t in senior_to_sub], dtype=float)
        coupons = np.array([t.coupon for t in senior_to_sub], dtype=float) / 12.0
        ids = [t.tranche_id for t in senior_to_sub]

        rows: List[dict] = []
        cum_loss = 0.0
        stepdown_month = int((self.structure.triggers or {}).get("stepdown_month", 36))

        for _, cf in pool_cf.iterrows():
            month = int(cf["month"])
            avail_int = float(cf["scheduled_interest"])
            avail_prin = float(
                cf["scheduled_principal"] + cf["prepay_principal"] + cf["recovery"]
            )
            period_loss = float(cf["loss"])
            cum_loss += period_loss

            # --- losses: bottom-up -----------------------------------
            loss_alloc = np.zeros_like(balances)
            remaining_loss = period_loss
            for idx in range(len(balances) - 1, -1, -1):
                if remaining_loss <= 0.0:
                    break
                take = min(balances[idx], remaining_loss)
                balances[idx] -= take
                loss_alloc[idx] += take
                remaining_loss -= take

            # --- interest: top-down ----------------------------------
            int_paid = np.zeros_like(balances)
            for idx in range(len(balances)):
                due = balances[idx] * coupons[idx]
                pay = min(due, avail_int)
                int_paid[idx] = pay
                avail_int -= pay
                if avail_int <= 0.0:
                    break

            # --- principal: sequential vs pro-rata -------------------
            prin_paid = np.zeros_like(balances)
            triggers_pass = self._triggers_passing(balances, cum_loss) and month >= stepdown_month
            if triggers_pass and balances.sum() > 0.0:
                weights = balances / balances.sum()
                target = np.minimum(weights * avail_prin, balances)
                # iterate once to reclaim any shortfall into remaining balance
                shortfall = avail_prin - target.sum()
                if shortfall > 1e-9:
                    for idx in range(len(balances)):
                        extra = min(balances[idx] - target[idx], shortfall)
                        target[idx] += extra
                        shortfall -= extra
                        if shortfall <= 0.0:
                            break
                prin_paid = target
                balances = balances - prin_paid
            else:
                # sequential senior-first
                for idx in range(len(balances)):
                    if avail_prin <= 0.0:
                        break
                    pay = min(balances[idx], avail_prin)
                    prin_paid[idx] = pay
                    balances[idx] -= pay
                    avail_prin -= pay

            for idx, tid in enumerate(ids):
                rows.append({
                    "month": month,
                    "tranche_id": tid,
                    "interest_paid": float(int_paid[idx]),
                    "principal_paid": float(prin_paid[idx]),
                    "balance_end": float(balances[idx]),
                    "loss_allocated": float(loss_alloc[idx]),
                })

        return pd.DataFrame(rows)
