"""run_full_demo.py - RMBS OAS Platform end-to-end.

Produces:
  * OAS + KR01 table for senior and mezz tranches of the canonical non-agency deal
  * Prepay S-curve plot (saved to ./outputs/)
  * HPI x rate scenario-ladder heatmap (saved to ./outputs/)

Runtime target: <3 min per module on a laptop.

Usage:
  python run_full_demo.py                 # full run
  RMBS_TEST_MODE=1 python run_full_demo.py  # auto-downscaled paths/loans for CI
"""

from __future__ import annotations

import os
import sys
import time
import warnings
import logging
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Dict, Iterator, List

# -----------------------------------------------------------------------------
# Path bootstrap so the script runs from anywhere
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Keep matplotlib headless - we only save files from the script
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger().setLevel(logging.ERROR)


# -----------------------------------------------------------------------------
# Timing helper
# -----------------------------------------------------------------------------
_SECTION_BUDGET_SECONDS = float(os.environ.get("RMBS_SECTION_BUDGET_S", "180.0"))


@contextmanager
def _timed(name: str, timings: Dict[str, float]) -> Iterator[None]:
    """Print wall time for a block and record it. Fails if > budget."""
    start = time.perf_counter()
    print(f"\n[ START ] {name}")
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        timings[name] = elapsed
        print(f"[ DONE  ] {name}  ({elapsed:.2f}s)")
        if elapsed > _SECTION_BUDGET_SECONDS:
            raise RuntimeError(
                f"Section '{name}' exceeded {_SECTION_BUDGET_SECONDS:.0f}s budget "
                f"(took {elapsed:.1f}s)"
            )


# -----------------------------------------------------------------------------
# Label derivation from the agency panel (needed for model training)
# -----------------------------------------------------------------------------
def _derive_training_labels(panel: pd.DataFrame) -> pd.DataFrame:
    """Derive prepaid_next_month, next_state from zero_bal_code / delinq_status.

    Freddie/Fannie zero_bal_code convention used here:
      01 = prepaid (voluntary payoff)
      03 = short-sale / third-party sale (credit event, liquidated)
      09 = REO (credit event, liquidated)
      06 = repurchase (neutral, treat as stay)
    """
    df = panel.copy()

    zb = df.get("zero_bal_code", pd.Series(["00"] * len(df))).astype(str)
    dq_raw = df.get("delinq_status", pd.Series(["0"] * len(df))).astype(str)
    dq = pd.to_numeric(dq_raw, errors="coerce").fillna(0.0)

    prepaid = (zb == "01").astype(int)
    dq_60plus = (dq >= 2).astype(int)
    liquidated = zb.isin(["03", "09"]).astype(int)

    df["prepaid_next_month"] = prepaid
    next_state = np.where(
        prepaid.to_numpy() == 1, "prepay",
        np.where(
            liquidated.to_numpy() == 1, "dq",
            np.where(dq_60plus.to_numpy() == 1, "dq", "stay"),
        ),
    )
    df["next_state"] = next_state
    return df


def _build_liquidated_tape(panel: pd.DataFrame) -> pd.DataFrame:
    """Build a small liquidated-loans frame (one row per defaulted loan) with LGD in (0,1)."""
    zb = panel.get("zero_bal_code", pd.Series([])).astype(str)
    liq = panel.loc[zb.isin(["03", "09"])].copy()
    if liq.empty:
        # Synthesize a liquidated sample so the severity fit has signal.
        n = min(len(panel), 200)
        liq = panel.sample(n, random_state=11).copy()

    ltv = pd.to_numeric(liq.get("ltv", pd.Series([80.0] * len(liq))), errors="coerce").fillna(80.0)
    fico = pd.to_numeric(liq.get("fico", pd.Series([720.0] * len(liq))), errors="coerce").fillna(720.0)
    # Heuristic LGD in (0.05, 0.65): higher LTV -> higher severity; higher FICO -> lower.
    ltv_term = (ltv.to_numpy() - 70.0) / 40.0
    fico_term = (720.0 - fico.to_numpy()) / 120.0
    lgd = 0.25 + 0.18 * ltv_term + 0.12 * fico_term
    rng = np.random.default_rng(17)
    lgd = np.clip(lgd + rng.normal(scale=0.05, size=len(lgd)), 0.05, 0.65)
    liq["lgd"] = lgd
    return liq


# -----------------------------------------------------------------------------
# Tranche selection helper
# -----------------------------------------------------------------------------
def _pick_senior_and_mezz(structure) -> List[str]:
    """From a TrancheStructure pick ids for one senior and one mezz bond."""
    ids = [t.tranche_id for t in structure.sorted_by_seniority()]
    # Canonical deal exposes A1 / A2 (senior), M1 / M2 (mezz), B1 / B2 (sub).
    senior_candidates = [tid for tid in ids if tid.upper().startswith("A")]
    mezz_candidates = [tid for tid in ids if tid.upper().startswith("M")]
    senior = senior_candidates[0] if senior_candidates else ids[0]
    mezz = mezz_candidates[0] if mezz_candidates else (
        ids[1] if len(ids) > 1 else ids[0]
    )
    return [senior, mezz]


# -----------------------------------------------------------------------------
# Waterfall adapter (CanonicalDeal.tranches is a DataFrame)
# -----------------------------------------------------------------------------
def _build_structure(deal):
    from module_b_pricing.waterfall import from_canonical_deal

    shim = type("DealShim", (), {})()
    tr = deal.tranches
    if isinstance(tr, pd.DataFrame):
        rows = []
        for _, r in tr.iterrows():
            rows.append({
                "tranche_id": r.get("tranche_id"),
                "class": r.get("class"),
                "initial_balance": r.get("initial_balance", 0.0),
                "coupon": r.get("coupon", 0.0),
                "subordination": r.get("subordination_pct", 0.0),
                "attach": r.get("attach_pct", 0.0),
                "detach": r.get("detach_pct", 1.0),
            })
        shim.tranches = rows
    else:
        shim.tranches = tr
    shim.triggers = getattr(deal, "triggers", {}) or {}
    return from_canonical_deal(shim)


# =============================================================================
# main()
# =============================================================================
def main() -> dict:
    timings: Dict[str, float] = {}

    # ---------------------------------------------------------------------
    # Section 1: Setup
    # ---------------------------------------------------------------------
    with _timed("1. setup", timings):
        try:
            from shared import plot_style
            if hasattr(plot_style, "apply"):
                plot_style.apply()
            elif hasattr(plot_style, "set_jpm_style"):
                plot_style.set_jpm_style()
        except Exception as exc:
            print(f"  plot_style unavailable: {exc}")

        outputs = PROJECT_ROOT / "outputs"
        outputs.mkdir(exist_ok=True)
        test_mode = os.environ.get("RMBS_TEST_MODE") == "1"
        if test_mode:
            print("  RMBS_TEST_MODE=1 detected -> using downscaled config")

    # ---------------------------------------------------------------------
    # Section 2: Macro data
    # ---------------------------------------------------------------------
    with _timed("2. macro load", timings):
        from module_a_data.macro_loader import (
            load_treasury_tenors, load_mortgage_rate, load_fhfa_hpi,
        )

        start_d, end_d = date(2015, 1, 1), date(2024, 12, 31)
        ust_long = load_treasury_tenors(start_d, end_d)
        mort = load_mortgage_rate(start_d, end_d)
        hpi_state = load_fhfa_hpi(start_d, end_d, level="state")

        print(f"  treasury rows={len(ust_long):,}   provenance={ust_long.attrs.get('_provenance','?')}")
        print(f"  mortgage rows={len(mort):,}      provenance={mort.attrs.get('_provenance','?')}")
        print(f"  hpi rows={len(hpi_state):,}      provenance={hpi_state.attrs.get('_provenance','?')}")

    # ---------------------------------------------------------------------
    # Section 3: Treasury bootstrap + Hull-White calibration
    # ---------------------------------------------------------------------
    with _timed("3. curve + HW calibration", timings):
        from module_a_curves.treasury_curve import bootstrap_from_tenors
        from module_a_curves.hull_white import HullWhite1F

        latest_date = ust_long["date"].max()
        snap = ust_long[ust_long["date"] == latest_date]
        tenor_yields: Dict[float, float] = {}
        for _, row in snap.iterrows():
            tenor_years = float(row["tenor_months"]) / 12.0
            y = float(row["yield"])
            # yields may be in pct (e.g. 4.35) or decimal (0.0435); normalise to decimal
            if y > 1.0:
                y = y / 100.0
            tenor_yields[tenor_years] = y

        val_date = pd.Timestamp(latest_date).date() if not isinstance(latest_date, date) else latest_date
        curve = bootstrap_from_tenors(tenor_yields, valuation_date=val_date, method="monotone_convex")
        hw = HullWhite1F.calibrate_to_curve(curve, a=0.05, sigma=0.008)
        print(f"  curve anchor={val_date}  n_tenors={len(tenor_yields)}")
        print(f"  HW params: a={hw.a:.3f}  sigma={hw.sigma:.4f}  r0={hw.r0:.4f}")

    # ---------------------------------------------------------------------
    # Section 4: Agency loader + feature frame
    # ---------------------------------------------------------------------
    with _timed("4. agency loader + features", timings):
        from module_a_data.agency_loader import load_agency_sample
        from module_a_data.features import build_feature_frame, MacroBundle

        n_loans = 5_000 if test_mode else 50_000
        panel = load_agency_sample([2018, 2019, 2020], n_loans=n_loans, seed=42)
        print(f"  agency panel rows={len(panel):,}  unique loans={panel['loan_id'].nunique():,}")
        print(f"  provenance={panel.attrs.get('_provenance','?')}")

        bundle = MacroBundle(
            mortgage_rate=mort,
            hpi_state=hpi_state,
            treasury_tenors=ust_long,
        )
        feat = build_feature_frame(panel, bundle)
        feat = _derive_training_labels(feat)
        print(f"  feature frame rows={len(feat):,}  cols={len(feat.columns)}")

    # ---------------------------------------------------------------------
    # Section 5: Fit three models
    # ---------------------------------------------------------------------
    with _timed("5. fit prepay/credit/severity", timings):
        from module_b_models.prepay_hazard import PrepayHazard
        from module_b_models.prepay_hazard import diagnose as diagnose_prepay
        from module_b_models.credit_competing import CreditCompeting
        from module_b_models.credit_competing import diagnose as diagnose_credit
        from module_b_models.severity_beta import SeverityBeta
        from module_b_models.severity_beta import diagnose as diagnose_sev

        prepay = PrepayHazard().fit(feat)
        credit = CreditCompeting().fit(feat)

        liq = _build_liquidated_tape(feat)
        severity = SeverityBeta().fit(liq)

        n_sample = min(5_000, len(feat))
        print("  prepay diagnose:", diagnose_prepay(prepay, feat.sample(n_sample, random_state=0)))
        print("  credit diagnose:", diagnose_credit(credit, feat.sample(n_sample, random_state=0)))
        print("  severity diagnose:", diagnose_sev(severity, liq))

    # ---------------------------------------------------------------------
    # Section 6: ABS-EE canonical deal + pool + waterfall
    # ---------------------------------------------------------------------
    with _timed("6. canonical deal + pool + waterfall", timings):
        from module_a_data.absee_loader import load_canonical_deal
        from module_b_pricing.pool import Pool
        from module_b_pricing.waterfall import Waterfall

        deal = load_canonical_deal()
        print(f"  deal={deal.deal_name}  loans={len(deal.loan_tape):,}  tranches={len(deal.tranches)}")

        loan_tape = deal.loan_tape.copy()
        if test_mode:
            loan_tape = loan_tape.head(50).copy().reset_index(drop=True)
            print(f"  [test mode] subsampled loan_tape -> {len(loan_tape)} loans")
        if "upb" not in loan_tape.columns and "current_balance" in loan_tape.columns:
            loan_tape["upb"] = loan_tape["current_balance"]
        if "wac" not in loan_tape.columns and "coupon" in loan_tape.columns:
            loan_tape["wac"] = loan_tape["coupon"]

        bal_series = loan_tape.get("current_balance", loan_tape.get("upb", pd.Series([0.0])))
        initial_balance = float(pd.to_numeric(bal_series, errors="coerce").fillna(0.0).sum())
        wac_series = pd.to_numeric(loan_tape.get("coupon", pd.Series([0.055])), errors="coerce")
        wac = float(wac_series.dropna().mean()) if len(wac_series.dropna()) else 0.055
        if wac > 1.0:  # coupons stored in percent, convert to decimal
            wac /= 100.0
            loan_tape["coupon"] = pd.to_numeric(loan_tape["coupon"], errors="coerce") / 100.0

        pool = Pool(
            loan_tape=loan_tape,
            prepay_model=prepay,
            credit_model=credit,
            severity_model=severity,
            wac=wac,
            initial_balance=initial_balance,
        )
        structure = _build_structure(deal)
        waterfall = Waterfall(structure)
        print(f"  pool initial_balance=${initial_balance:,.0f}  wac={wac:.4f}")
        print(f"  structure: {[t.tranche_id for t in structure.sorted_by_seniority()]}")

    # ---------------------------------------------------------------------
    # Section 7: MC pricer + OAS + KR01
    # ---------------------------------------------------------------------
    with _timed("7. MC pricing + OAS + KR01", timings):
        from module_b_pricing.mc_pricer import MCPricer
        from module_b_pricing.greeks import kr01

        n_paths = 16 if test_mode else 512
        horizon = 60 if test_mode else 360
        pricer = MCPricer(
            curve=curve, hw_model=hw, pool=pool, waterfall=waterfall,
            n_paths=n_paths, seed=42, horizon_months=horizon,
        )

        tranche_ids = _pick_senior_and_mezz(structure)
        print(f"  pricing tranches: {tranche_ids}  n_paths={pricer.n_paths}")

        tranche_face = {
            t.tranche_id: float(t.initial_balance)
            for t in structure.sorted_by_seniority()
        }

        rows = []
        for tid in tranche_ids:
            model_price = pricer.price_tranche(tid, oas_bps=0.0)
            face = tranche_face.get(tid, model_price)
            try:
                oas = pricer.solve_oas(tid, target_price=face, tol=1e-4)
            except Exception as exc:
                print(f"  [warn] solve_oas failed for {tid}: {exc}")
                oas = float("nan")
            kr = kr01(pricer, tid, bump_bps=1.0)
            row = {
                "tranche_id": tid,
                "face_value": face,
                "model_price_oas0": model_price,
                "oas_bps": oas,
            }
            row.update({f"KR01_{int(t)}Y": v for t, v in kr.items()})
            rows.append(row)

    # ---------------------------------------------------------------------
    # Section 8: Build OAS + KR01 table
    # ---------------------------------------------------------------------
    with _timed("8. build OAS+KR01 table", timings):
        oas_kr01 = pd.DataFrame(rows).set_index("tranche_id")
        outpath_csv = PROJECT_ROOT / "outputs" / "oas_kr01.csv"
        oas_kr01.to_csv(outpath_csv)
        print("\n  OAS + KR01 (per 1bp):")
        print(oas_kr01.to_string())
        print(f"\n  written -> {outpath_csv}")

    # ---------------------------------------------------------------------
    # Section 9: S-curve plot
    # ---------------------------------------------------------------------
    with _timed("9. S-curve plot", timings):
        incentive_bps = np.linspace(-200.0, 400.0, 121)
        fig, ax = plt.subplots(figsize=(8.0, 5.0))
        for b, label in [(0.0, "burnout=0.0"), (0.3, "burnout=0.3"), (0.6, "burnout=0.6")]:
            smm = prepay.s_curve(incentive_bps, burnout=b)
            cpr = 1.0 - (1.0 - np.clip(smm, 0.0, 0.999)) ** 12
            ax.plot(incentive_bps, cpr * 100.0, label=label, linewidth=2.0)
        ax.set_xlabel("Rate incentive (bps, WAC - market)")
        ax.set_ylabel("Annualised CPR (%)")
        ax.set_title("Prepay S-curve (trained on agency lookalike)")
        ax.legend(loc="best", frameon=False)
        ax.grid(True, alpha=0.3)
        scurve_path = PROJECT_ROOT / "outputs" / "s_curve.png"
        fig.tight_layout()
        fig.savefig(scurve_path, dpi=140)
        plt.close(fig)
        print(f"  written -> {scurve_path}")

    # ---------------------------------------------------------------------
    # Section 10: Scenario ladder heatmap
    # ---------------------------------------------------------------------
    with _timed("10. scenario ladder", timings):
        from module_b_risk.scenario_engine import ScenarioEngine

        engine = ScenarioEngine(pricer)
        scen_df = engine.run_all(tranche_ids)
        scen_df.to_csv(PROJECT_ROOT / "outputs" / "scenario_grid.csv")

        # Reshape: pick prepay_mult = 1.0 slice -> rows=HPI, cols=rate
        slice_df = scen_df.xs(1.0, level="prepay_mult")
        senior_col = tranche_ids[0]
        if senior_col not in slice_df.columns:
            candidates = [c for c in slice_df.columns if senior_col in str(c)]
            senior_col = candidates[0] if candidates else slice_df.columns[0]

        pivot = slice_df[senior_col].unstack("rate_shock_bps")
        pivot = pivot.sort_index(ascending=False)
        pivot = pivot.reindex(sorted(pivot.columns), axis=1)

        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"{int(c):+d}bp" for c in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([f"{float(r)*100:+.0f}%" for r in pivot.index])
        ax.set_xlabel("Rate shock (bps)")
        ax.set_ylabel("HPI shock (%)")
        ax.set_title(f"Scenario price grid - {senior_col} (prepay_mult=1.0)")
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.values[i, j]
                if np.isfinite(val):
                    ax.text(j, i, f"{val:,.2f}", ha="center", va="center",
                            fontsize=8, color="black")
        fig.colorbar(im, ax=ax, label="Tranche price")
        heatmap_path = PROJECT_ROOT / "outputs" / "scenario_heatmap.png"
        fig.tight_layout()
        fig.savefig(heatmap_path, dpi=140)
        plt.close(fig)
        print(f"  scenarios rows={len(scen_df)}")
        print(f"  written -> {heatmap_path}")

    # ---------------------------------------------------------------------
    # Section 11: KR01 risk ladder (bar chart per tranche)
    # ---------------------------------------------------------------------
    with _timed("11. KR01 risk ladder", timings):
        kr_cols = [c for c in oas_kr01.columns if str(c).startswith("KR01_")]
        kr_tenors = [float(c.replace("KR01_", "").replace("Y", "")) for c in kr_cols]

        fig, ax = plt.subplots(figsize=(9.0, 5.5))
        x = np.arange(len(kr_tenors))
        width = 0.4
        for i, tid in enumerate(oas_kr01.index):
            vals = oas_kr01.loc[tid, kr_cols].astype(float).values
            offset = (i - (len(oas_kr01) - 1) / 2) * width
            ax.bar(x + offset, vals, width=width, label=str(tid),
                   edgecolor="black", linewidth=0.6)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(t)}Y" for t in kr_tenors])
        ax.set_xlabel("Key-rate tenor")
        ax.set_ylabel("KR01 ($ per 1bp bump)")
        ax.set_title("Key-rate risk ladder by tranche")
        ax.legend(title="Tranche", frameon=False, loc="best")
        ax.grid(axis="y", alpha=0.3)
        kr01_path = PROJECT_ROOT / "outputs" / "kr01_risk_ladder.png"
        fig.tight_layout()
        fig.savefig(kr01_path, dpi=140)
        plt.close(fig)
        print(f"  written -> {kr01_path}")

    # ---------------------------------------------------------------------
    # Section 12: Hull-White path fan + bootstrapped curve overlay
    # ---------------------------------------------------------------------
    with _timed("12. HW path fan + curve", timings):
        n_show = 30
        n_steps = 60
        dt = 1.0 / 12.0
        paths = hw.simulate(n_paths=n_show, n_steps=n_steps, dt=dt, seed=11,
                            antithetic=True)
        t_grid = np.arange(n_steps + 1) * dt

        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(13.0, 5.0), gridspec_kw={"width_ratios": [1.4, 1.0]}
        )

        # left panel: HW path fan with quantile envelope
        for p in range(n_show):
            ax1.plot(t_grid, paths[p] * 100.0, color="steelblue", alpha=0.25,
                     linewidth=0.8)
        q_lo = np.quantile(paths, 0.10, axis=0) * 100.0
        q_hi = np.quantile(paths, 0.90, axis=0) * 100.0
        q_med = np.quantile(paths, 0.50, axis=0) * 100.0
        ax1.fill_between(t_grid, q_lo, q_hi, color="steelblue", alpha=0.20,
                         label="10-90% envelope")
        ax1.plot(t_grid, q_med, color="navy", linewidth=2.0, label="median path")
        ax1.set_xlabel("Time (years)")
        ax1.set_ylabel("Short rate (%)")
        ax1.set_title(f"Hull-White 1F paths (a={hw.a:.3f}, sigma={hw.sigma:.4f})")
        ax1.legend(frameon=False, loc="best")
        ax1.grid(True, alpha=0.3)

        # right panel: bootstrapped zero curve
        zero_grid = np.linspace(0.25, 30.0, 120)
        zeros = np.array([curve.zero_rate(float(t)) for t in zero_grid]) * 100.0
        ax2.plot(zero_grid, zeros, color="darkgreen", linewidth=2.0,
                 label="Zero rate")
        # node markers
        node_t = curve._tenors
        node_z = np.array([curve.zero_rate(float(t)) for t in node_t]) * 100.0
        ax2.scatter(node_t, node_z, color="darkgreen", s=30, zorder=5,
                    label="Bootstrap nodes")
        ax2.set_xlabel("Tenor (years)")
        ax2.set_ylabel("Zero rate (%)")
        ax2.set_title("Bootstrapped Treasury zero curve")
        ax2.legend(frameon=False, loc="best")
        ax2.grid(True, alpha=0.3)

        hw_path = PROJECT_ROOT / "outputs" / "hw_paths_and_curve.png"
        fig.tight_layout()
        fig.savefig(hw_path, dpi=140)
        plt.close(fig)
        print(f"  written -> {hw_path}")

    # ---------------------------------------------------------------------
    # Section 13: 3D scenario surface (HPI x Rate x Tranche price)
    # ---------------------------------------------------------------------
    with _timed("13. 3D scenario surface", timings):
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers projection)

        slice_df = scen_df.xs(1.0, level="prepay_mult")
        senior_col = tranche_ids[0]
        if senior_col not in slice_df.columns:
            cands = [c for c in slice_df.columns if senior_col in str(c)]
            senior_col = cands[0] if cands else slice_df.columns[0]

        pivot = slice_df[senior_col].unstack("rate_shock_bps")
        pivot = pivot.sort_index(ascending=True)
        pivot = pivot.reindex(sorted(pivot.columns), axis=1)

        rate_axis = np.array(pivot.columns, dtype=float)
        hpi_axis = np.array(pivot.index, dtype=float) * 100.0
        R, H = np.meshgrid(rate_axis, hpi_axis)
        Z = pivot.values.astype(float) / 1e6  # millions

        fig = plt.figure(figsize=(11.0, 6.5))
        ax = fig.add_subplot(111, projection="3d")
        surf = ax.plot_surface(
            R, H, Z, cmap="RdYlGn", edgecolor="black", linewidth=0.3,
            alpha=0.9, antialiased=True,
        )
        ax.contour(R, H, Z, zdir="z", offset=Z.min(), cmap="RdYlGn", alpha=0.5)
        ax.set_xlabel("Rate shock (bps)")
        ax.set_ylabel("HPI shock (%)")
        ax.set_zlabel("Tranche price ($mm)")
        ax.set_title(f"Scenario price surface - {senior_col} (prepay_mult=1.0)")
        ax.view_init(elev=22, azim=-58)
        fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.10, label="$mm")
        surface_path = PROJECT_ROOT / "outputs" / "scenario_surface_3d.png"
        fig.tight_layout()
        fig.savefig(surface_path, dpi=140)
        plt.close(fig)
        print(f"  written -> {surface_path}")

    # ---------------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------------
    total = sum(timings.values())
    print("\n" + "=" * 70)
    print(f"  TOTAL: {total:.2f}s across {len(timings)} sections")
    print("=" * 70)
    for k, v in timings.items():
        print(f"    {k:<40s} {v:>7.2f}s")

    return {
        "oas_kr01_table": oas_kr01,
        "scurve_path": scurve_path,
        "s_curve_png": scurve_path,  # alias for test compatibility
        "scenario_grid": scen_df,
        "heatmap_path": heatmap_path,
        "kr01_path": kr01_path,
        "hw_path": hw_path,
        "surface_path": surface_path,
        "timings": timings,
    }


if __name__ == "__main__":
    main()
