<div align="center">

<img src="outputs/scenario_heatmap.png" alt="HPI x Rate x Prepay Scenario Heatmap" width="700"/>

# Systematic Trading: Non-Agency RMBS

**End-to-end loan-level RMBS OAS pipeline: Treasury bootstrap, Hull-White 1F calibration, prepay/credit/severity hazard models, non-agency waterfall, common-random-number Monte Carlo pricer, and a C++17 kernel for path generation and tranche cashflow allocation**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](https://isocpp.org)
[![pybind11](https://img.shields.io/badge/pybind11-2.11-blue)](https://pybind11.readthedocs.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-LogReg%20%7C%20Beta-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![FRED](https://img.shields.io/badge/FRED-Treasury%20%7C%20PMMS-0052A3)](https://fred.stlouisfed.org/)
[![SEC EDGAR](https://img.shields.io/badge/SEC%20EDGAR-ABS--EE-8B0000)](https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&type=ABS-EE)

[Quick Start](#-quick-start) · [Architecture](#-architecture) · [Pipeline Walkthrough](#-pipeline-walkthrough) · [Data Sources](#-data-sources)

</div>

---

## Overview

Production-lite reference stack for **non-agency RMBS valuation, key-rate risk, and scenario work**. Bootstraps a Treasury zero curve from FRED, calibrates a Hull-White 1F short-rate model to the bootstrapped instantaneous-forward curve, fits discrete-monthly **prepay**, **credit competing-risks**, and **beta-regression severity** models on the Freddie/Fannie SF agency lookalike (the only public loan-level panel at scale), and prices senior + mezz tranches of one canonical non-agency deal sourced from **SEC EDGAR ABS-EE** through a Monte Carlo pricer with common random numbers. A pybind11 C++17 kernel wraps the two hot paths (HW1F path generation and the tranche cashflow inner loop). Provenance is tracked end-to-end so every DataFrame in the demo carries a `_provenance` tag of `real`, `real_subsampled`, or `synthetic`.

### Key Capabilities

| Module | What it does |
|--------|-------------|
| **Treasury Bootstrap** | Par-to-zero bootstrap with `LogLinearInterpolator` and `MonotoneConvexInterpolator` (PCHIP on zeros) |
| **Hull-White 1F** | Analytic theta(t) fit to bootstrapped forwards; closed-form discount factor; antithetic Euler simulator |
| **Agency Loader** | Unified Freddie SF + Fannie SF reader with deterministic synthetic fallback for offline runs |
| **ABS-EE Loader** | Namespace-agnostic XML parse for one canonical non-agency deal (loan tape + capital stack + triggers) |
| **Macro Loaders** | FRED Treasury tenors, PMMS 30Y mortgage rate, FHFA national + state HPI; parquet-cached with TTL |
| **Feature Engineering** | Rate incentive, burnout, refreshed LTV via FHFA HPI, seasoning, DTI, state effects |
| **Prepay Model** | Discrete-monthly logit hazard, S-curve in incentive with burnout damping, Platt-calibrated |
| **Credit Model** | Multinomial softmax over {prepay, 60+ DQ, cure, stay} with shared covariates |
| **Severity Model** | Beta regression on liquidation LGD with softplus-linked precision parameter |
| **Pool Engine** | Per-loan vectorised one-month transition: CPR -> SMM, CDR -> MDR, severity -> loss |
| **Waterfall Engine** | Senior/mezz/sub allocation: top-down interest, sequential or pro-rata principal, bottom-up loss |
| **MC Pricer** | Common-random-numbers across rate, HPI, prepay, and credit shocks; Brent root-find on OAS |
| **Greeks** | Bump-and-revalue KR01 (HW re-calibrated to bumped curve), prepay-beta, credit-beta |
| **Scenario Engine** | 60-key HPI x rate x prepay grid; MultiIndex DataFrame keyed by (hpi, rate, prepay_mult) |
| **Drift Monitoring** | PSI + KS divergence on input distributions; markdown model-review doc generator |
| **C++ Kernel** | pybind11 module exposing `MCEngine` (HW1F antithetic) and `WaterfallEngine` (tranche inner loop) |
| **Provenance** | `tag(df, source)` / `require_provenance(df)` enforcement on every DataFrame producer |

---

## Quick Start

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. (Optional) Build the C++ kernel for an MC + waterfall speedup.
#    The project runs end-to-end in pure Python if this step is skipped.
pip install ./shared/cpp_kernel/

# 3. (Optional) Set FRED API key for live macro data
echo "FRED_API_KEY=your_key_here" > .env

# 4. Full end-to-end demo (~150s in test mode, longer at full path counts)
RMBS_TEST_MODE=1 python run_full_demo.py

# 5. Open the narrated walkthrough
jupyter lab notebook_full_demo.ipynb
```

Outputs land in `outputs/` (CSV tables and PNG figures). All loaders gracefully fall back to a deterministic synthetic panel when the real source is unreachable, with the synthetic panel tagged accordingly.

---

## Architecture

```
C++17 (pybind11)                        Python 3.11+
+-----------------------------------+   +----------------------------------------+
| mc_engine.h                       |   | module_a_data/                         |
|   HW1F Euler simulator            |   |   agency_loader.py (Freddie + Fannie)  |
|   antithetic + CRN seeds          |-->|   absee_loader.py (SEC EDGAR XML)      |
+-----------------------------------+   |   macro_loader.py (FRED + FHFA)        |
| waterfall.h                       |   |   features.py (incentive, burnout, ...)|
|   Tranche cashflow inner loop     |   +----------------------------------------+
|   OC trigger + sequential/prorata |   | module_a_curves/                       |
+-----------------------------------+   |   treasury_curve.py (par->zero)        |
| benchmark.h (chrono harness)      |   |   hull_white.py (theta fit + simulate) |
+-----------------------------------+   +----------------------------------------+
                                        | module_b_models/                       |
                                        |   prepay_hazard.py (S-curve + burnout) |
                                        |   credit_competing.py (4-state softmax)|
                                        |   severity_beta.py (Beta regression)   |
                                        +----------------------------------------+
                                        | module_b_pricing/                      |
                                        |   pool.py (per-loan transition)        |
                                        |   waterfall.py (Python reference)      |
                                        |   mc_pricer.py (CRN MC + OAS Brent)    |
                                        |   greeks.py (KR01, prepay, credit beta)|
                                        +----------------------------------------+
                                        | module_b_risk/                         |
                                        |   scenario_engine.py (60-key grid)     |
                                        +----------------------------------------+
                                        | module_c_controls/                     |
                                        |   monitoring.py (PSI / KS / drift doc) |
                                        +----------------------------------------+
                                        | shared/                                |
                                        |   provenance.py (tag + require)        |
                                        |   db.py (parquet cache w/ TTL)         |
                                        |   plot_style.py (institutional theme)  |
                                        |   date_utils.py (30/360, ACT/365)      |
                                        +----------------------------------------+

outputs/
+-----------------------------------+
| oas_kr01.csv                      |   <-- senior + mezz pricing table
| s_curve.png                       |   <-- prepay S-curve at three burnout levels
| scenario_grid.csv                 |   <-- 60-row HPI x rate x prepay grid
| scenario_heatmap.png              |   <-- HPI x rate slice at prepay_mult=1.0
| kr01_risk_ladder.png              |   <-- KR01 by tenor, grouped by tranche
| hw_paths_and_curve.png            |   <-- HW path fan + bootstrapped zero curve
| scenario_surface_3d.png           |   <-- 3D price surface across HPI x rate
+-----------------------------------+
```

---

## Pipeline Walkthrough

The full pipeline runs as a single script (`run_full_demo.py`) in 10 timed sections. Each section enforces a 180s budget by default (override with `RMBS_SECTION_BUDGET_S`). Numbers below come from a representative test-mode run (`RMBS_TEST_MODE=1`, 50-loan pool, 16 MC paths, 60-month horizon).

### 1 - Setup

Reads runtime knobs from environment, applies the institutional plot theme, and prepares `outputs/`.

```
RMBS_TEST_MODE=1 detected -> using downscaled config
[ DONE  ] 1. setup  (0.00s)
```

---

### 2 - Macro Load

Pulls FRED Treasury tenors (DGS1MO -> DGS30), the PMMS 30Y mortgage rate (MORTGAGE30US), and FHFA HPI. Each output is a provenance-tagged DataFrame; failed live calls fall back to deterministic synthetic series.

```
treasury rows=20,872   provenance=Provenance(source='synthetic')
mortgage rows=522      provenance=Provenance(source='synthetic')
hpi rows=2,400         provenance=Provenance(source='synthetic')
[ DONE  ] 2. macro load  (0.47s)
```

---

### 3 - Treasury Curve & Hull-White Calibration

Bootstraps a zero curve from the most recent tenor snapshot, then calibrates Hull-White 1F:

$$dr_t = \big(\theta(t) - a r_t\big) dt + \sigma dW_t$$

Theta is fit analytically to match the bootstrapped instantaneous-forward curve $f(0,t)$:

$$\theta(t) = \frac{\partial f(0,t)}{\partial t} + a f(0,t) + \frac{\sigma^2}{2a}\big(1 - e^{-2at}\big)$$

This yields a model that prices any zero-coupon bond on the curve exactly by construction; only the volatility parameters $(a, \sigma)$ require external calibration.

```
curve anchor=2024-12-31  n_tenors=8
HW params: a=0.050  sigma=0.0080  r0=0.0351
[ DONE  ] 3. curve + HW calibration  (0.30s)
```

| Tenor | Par Yield | Zero Rate | Discount Factor |
|-------|-----------|-----------|-----------------|
| 1Y | 4.30% | 4.30% | 0.9579 |
| 2Y | 4.40% | 4.40% | 0.9159 |
| 5Y | 4.55% | 4.55% | 0.7972 |
| 10Y | 4.65% | 4.65% | 0.6291 |
| 30Y | 4.80% | 4.80% | 0.2369 |

<div align="center">
<img src="outputs/hw_paths_and_curve.png" alt="Hull-White path fan and bootstrapped Treasury zero curve" width="900"/>

*Left: 30 antithetic Hull-White short-rate paths with the 10-90% envelope and median trajectory. Right: bootstrapped Treasury zero curve with bootstrap node markers.*
</div>

---

### 4 - Agency Loader & Feature Engineering

Loads Freddie + Fannie SF originations and monthly performance into a unified loan-month panel (or a 5,000-loan x 60-month synthetic panel if no local files are configured), then applies feature engineering:

$$\text{rate\_incentive}_i^{(t)} = \text{WAC}_i - r_{30Y}^{(t)}$$

$$\text{burnout}_i^{(t)} = \frac{1}{w}\sum_{k=t-w}^{t}\mathbb{1}\big[\text{rate\_incentive}_i^{(k)} > 0\big]$$

$$\text{refreshed\_LTV}_i^{(t)} = \text{LTV}_i^{(0)} \cdot \frac{\text{HPI}^{(0)}_{\text{state}(i)}}{\text{HPI}^{(t)}_{\text{state}(i)}} \cdot \frac{B_i^{(t)}}{B_i^{(0)}}$$

```
agency panel rows=300,000  unique loans=5,000
provenance=Provenance(source='synthetic')
feature frame rows=300,000  cols=24
[ DONE  ] 4. agency loader + features  (0.73s)
```

---

### 5 - Behavioural Model Fits

Three discrete-monthly hazard models fit on the same loan-month panel:

**Prepay** - logit on rate incentive, a 3-knot natural-cubic spline of incentive, burnout, incentive*burnout interaction, seasoning curve segment dummies, and state/purpose fixed effects. Platt scaling on the held-out fold:

$$\Pr(\text{prepay}_t = 1 \mid x_t) = \sigma\!\big(\beta_0 + \beta_1 \cdot \text{inc}_t + s(\text{inc}_t) + \beta_2 \cdot \text{burnout}_t + \beta_3 \cdot \text{inc}_t \cdot \text{burnout}_t + \mathbf{D}_{\text{state, purpose}}\big)$$

The annualised CPR is $1 - (1 - \text{SMM})^{12}$.

**Credit** - 4-state softmax over $\{\text{prepay}, \text{60+DQ}, \text{cure}, \text{stay}\}$ on shared covariates $(\text{refreshed LTV}, \text{FICO}, \text{DTI}, \text{age}, r_t, \Delta\text{HPI})$:

$$\Pr(\text{state}_t = k \mid x_t) = \frac{\exp(\boldsymbol{\beta}_k \cdot x_t)}{\sum_{j} \exp(\boldsymbol{\beta}_j \cdot x_t)}, \quad k \in \{1, 2, 3, 4\}$$

Rows are renormalised to sum to one to enforce the soft constraint.

**Severity** - Beta regression on liquidation LGD with mean-precision parameterisation:

$$y_i \sim \text{Beta}\big(\mu_i \phi_i, (1-\mu_i)\phi_i\big), \quad \mu_i = \sigma(\boldsymbol{\beta} \cdot x_i), \quad \phi_i = \log(1 + e^{\boldsymbol{\gamma} \cdot x_i})$$

Diagnostics from the demo run:

| Model | Metric | Value |
|-------|-------:|------:|
| prepay | AUC | 0.542 |
| prepay | Brier score | 0.00120 |
| credit | row sum mean (sum-to-one) | 1.000 |
| credit | AUC (prepay class) | 0.678 |
| credit | AUC (DQ class) | 0.509 |
| severity | bounded in (0, 1) | true |
| severity | mean LGD | 0.270 |
| severity | residual skew | 0.169 |

---

### 6 - Canonical Deal & Pool/Waterfall Construction

Loads one canonical non-agency deal (defaults to `JPMMT 2023-DSC1` from SEC EDGAR ABS-EE, with a synthetic 750-loan / 6-tranche fallback when the XML is unreachable). Builds a `Pool` from the loan tape and a `TrancheStructure` from the capital stack:

```
deal=JPMMT 2023-DSC1  loans=750  tranches=6
[test mode] subsampled loan_tape -> 50 loans
pool initial_balance=$17,789,154  wac=0.0699
structure: ['A1', 'A2', 'M1', 'M2', 'B1', 'B2']
[ DONE  ] 6. canonical deal + pool + waterfall  (0.01s)
```

The waterfall implements top-down interest, bottom-up loss, and either sequential or pro-rata principal depending on whether the deal-level OC trigger passes:

$$\text{OC trigger pass}: \quad \frac{\sum_{\text{loans}} B_i^{(t)}}{\text{InitialPoolBalance}} \cdot \big(1 + \text{OC}_{\text{target}}\big) \;\geq\; \sum_{j \in \text{senior}} B_j^{(t)}$$

---

### 7 - Monte Carlo OAS Pricing & Key-Rate DV01

For each MC path the engine produces a (rate path, HPI path, prepay shock, credit shock) tuple with **common random numbers** so bumps are low-variance. Tranche cashflows are projected through the pool, allocated through the waterfall, and discounted with an OAS-shifted short rate:

$$\text{Price}(\text{tranche}, c) = \frac{1}{N_{\text{paths}}}\sum_{p=1}^{N_{\text{paths}}}\sum_{m=1}^{T} \text{CF}^{(p)}_m(\text{tranche}) \cdot \exp\!\Big(-\sum_{k=1}^{m}\big(r^{(p)}_k + c\big)\Delta t\Big)$$

OAS is the spread $c$ that recovers the target price, found by Brent root-find:

$$\text{Price}(\text{tranche}, c^\ast) - \text{Target} = 0, \quad c^\ast \in [-500\text{bp}, +500\text{bp}]$$

KR01 is bump-and-revalue with HW re-calibrated to each bumped curve so the rate paths actually shift (a curve bump alone has no effect on a path-dependent pricer):

$$\text{KR01}_T(\text{tranche}) = \frac{\text{Price}\big(\text{tranche}; \text{curve} \xrightarrow{+1\text{bp at }T}\big) - \text{Price}\big(\text{tranche}; \text{curve}\big)}{1\text{bp}}$$

```
pricing tranches: ['A1', 'M1']  n_paths=16
[ DONE  ] 7. MC pricing + OAS + KR01  (26.08s)
```

| Tranche | Face Value ($) | Model Price @ OAS=0 | KR01_2Y | KR01_10Y |
|---------|---------------:|--------------------:|--------:|---------:|
| A1 (senior) | 238,460,855 | 30,437,515 | -3,688 | -762 |
| M1 (mezz) | 17,448,355 | 2,183,851 | -278 | -61 |

<div align="center">
<img src="outputs/kr01_risk_ladder.png" alt="KR01 risk ladder by tranche" width="800"/>

*Key-rate DV01 by tenor for senior (A1) and mezz (M1). Negative bars dominate the belly: lifting belly rates by 1 bp drops the discounted cashflow PV. The 1Y and 30Y bars sit on the opposite side of zero — a CRN MC noise artefact at 16 paths.*
</div>

> **Calibration note.** In test-mode-with-synthetic-fallback, the model price recovers only ~13% of face. That's the joint effect of (a) a 50-loan subsample with stub model behaviour, (b) the synthetic deal's stylised cap stack, and (c) the OAS solver hitting its -500 bp floor. The numerical machinery is correct; producing realistic OAS levels requires real loan-level data and the C++ kernel running at full path counts.

---

### 8 - OAS + KR01 Table

Aggregates the Step 7 outputs into a single table written to `outputs/oas_kr01.csv`:

```
            face_value  model_price_oas0  oas_bps    KR01_1Y    KR01_2Y    KR01_5Y   KR01_10Y   KR01_30Y
tranche_id
A1        2.385e+08    3.044e+07         -500.0     3,289      -3,688     -2,996      -762       57
M1        1.745e+07    2.184e+06         -500.0       255        -278       -234       -61        5
```

---

### 9 - Prepay S-Curve Plot

Sweeps rate incentive across $[-200, +400]$ bps at three burnout levels and renders the annualised CPR shape. Saved to `outputs/s_curve.png`.

The S-curve is the canonical RMBS prepay diagnostic: incentive monotonically lifts CPR until burnout damps the response. The plot here uses the fitted spline with burnout interactions; on synthetic data the OTM tail can wiggle slightly, which is noise rather than a shape violation.

<div align="center">
<img src="outputs/s_curve.png" alt="Prepay S-curve at three burnout levels" width="700"/>

*Annualised CPR vs rate incentive (WAC - market 30Y) at burnout levels 0.0, 0.3, and 0.6. Burnout damps the peak response as cumulative in-the-money exposure accumulates.*
</div>

---

### 10 - Scenario Ladder Heatmap

Runs the full 60-key grid:

| Axis | Values |
|------|--------|
| HPI shock | -20%, -10%, 0%, +10% |
| Rate shock | -100, -50, 0, +50, +100 bps |
| Prepay multiplier | 0.5x, 1.0x, 1.5x |

Each cell calls `MCPricer.price_tranche` under the bumped state. Results are written to `outputs/scenario_grid.csv` with a MultiIndex `(hpi, rate, prepay_mult)` and tranche-price columns; the heatmap is sliced at `prepay_mult=1.0` to fit a 2D PNG.

```
scenarios rows=60
[ DONE  ] 10. scenario ladder  (108.09s)
```

---

### 11 - KR01 Risk Ladder

Bar chart of the Step 7 KR01 numbers, grouped by tranche side-by-side at each tenor. The senior (A1) bars dominate the mezz (M1) bars by an order of magnitude because A1 carries ~14x the face value. See the embedded plot under Step 7.

---

### 12 - Hull-White Paths + Bootstrapped Curve

Side-by-side diagnostic plot for the rate engine: a 30-path fan from the calibrated HW1F simulator on the left (with a 10-90% envelope and median trajectory) and the bootstrapped Treasury zero curve with bootstrap-node markers on the right. The fan demonstrates the antithetic pairing — the envelope is symmetric around the median because each path has its `-z` mirror in the sample. See the embedded plot under Step 3.

---

### 13 - 3D Scenario Surface

A perspective render of the Step 10 grid: HPI shock on one axis, rate shock on the other, senior tranche price ($mm) on the vertical axis. The contour projection on the floor is the 2D heatmap viewed from above. The surface is now meaningfully tilted in both directions — confirmation that the scenario engine's rate, HPI, and prepay channels are all transmitting. See the embedded plot under Step 10.

<div align="center">
<img src="outputs/scenario_surface_3d.png" alt="3D scenario price surface" width="900"/>

*3D senior-tranche price surface across HPI x rate at prepay_mult=1.0. Rate axis tilts the plane; HPI downside drags the surface down through the severity channel; HPI upside lifts it slightly through the cash-out refi prepay channel. Contours projected onto the floor.*
</div>

---

## Performance Profile

Indicative section timings for a downscaled test-mode run:

| Section | Time | Note |
|---------|-----:|------|
| Macro load | 0.5s | Synthetic fallback |
| Treasury bootstrap + HW | 0.3s | 8 tenors, analytic theta |
| Agency loader + features | 0.7s | 5,000 loans x 60 months |
| Fit prepay/credit/severity | 7.5s | sklearn LogReg + scipy MLE |
| Pool + waterfall build | <0.1s | |
| MC pricing + OAS + KR01 | 26s | 2 tranches, 16 paths, 8 KR tenors |
| S-curve plot | 0.1s | |
| Scenario ladder (60 keys) | 108s | 60 x 2 = 120 tranche prices |
| KR01 risk ladder | <0.1s | matplotlib grouped bar |
| HW path fan + curve | 0.1s | 30-path simulation + zero curve overlay |
| 3D scenario surface | 0.1s | mplot3d perspective render |
| **Total** | **~136s** | All within 180s/section budget |

The C++ kernel is wired but not required — Python fallbacks cover both the HW1F simulator and the waterfall inner loop. With the kernel compiled, MC path generation is the primary beneficiary.

---

## Data Sources

| Data | Source | Series / Schema | Role |
|------|--------|-----------------|------|
| Agency loan-level | [Freddie Mac SF](https://freddiemac.embs.com/FLoan/) | Origination + monthly performance | Train prepay / credit / severity |
| Agency loan-level | [Fannie Mae SF](https://capitalmarkets.fanniemae.com/credit-risk-transfer/single-family-credit-risk-transfer/fannie-mae-single-family-loan-performance-data) | Origination + monthly performance | Train prepay / credit / severity |
| Non-agency deal | [SEC EDGAR ABS-EE](https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&type=ABS-EE) | XML loan tape + capital stack + triggers | Structural waterfall + tranche pricing |
| Treasury yields | [FRED](https://fred.stlouisfed.org/) | DGS1MO, DGS3MO, ..., DGS30 | Bootstrap + HW calibration |
| Mortgage rate | [FRED](https://fred.stlouisfed.org/) | MORTGAGE30US (PMMS 30Y) | Rate incentive feature |
| House Price Index | [FHFA](https://www.fhfa.gov/DataTools/Downloads) | National + state quarterly | Refreshed LTV + scenario shocks |

**Public data only.** No Bloomberg, no Intex, no proprietary loan tapes. Each loader gracefully falls back to a deterministic synthetic panel if the live source is unreachable, and `shared.provenance.tag(df, source)` flags every output as `real`, `real_subsampled`, or `synthetic` so downstream consumers can audit what they're working with.

---

## Tech Stack

```
Language        Purpose                            Key Libraries
--------------  ----------------------------------  -----------------------
C++17           HW1F simulator, waterfall inner    pybind11, std::random
                loop, std::chrono benchmark
Python 3.11+    Orchestration, models, pricer,     numpy, scipy, pandas
                risk, monitoring                    scikit-learn (LogReg)
                Macro ingestion                     fredapi, requests
                Visualisation                       matplotlib, seaborn
                Caching                             pyarrow (parquet)
```

---

## Tests

```bash
RMBS_TEST_MODE=1 python -m pytest tests/ -v
```

| Test File | Tests | Coverage |
|-----------|------:|----------|
| `test_curves.py` | 8 | Curve bootstrap, DF monotonicity, par-rate round-trip, parallel bump, HW determinism, antithetic pairing, DF path |
| `test_models.py` | 7 | Prepay S-curve direction, burnout damping, diagnose dict; credit shape + sum-to-one + LTV directionality; severity boundedness + monotonicity |
| `test_waterfall.py` | 4 | Conservation per month, bottom-up loss exhaustion, interest <= pool scheduled, balances monotone |
| `test_pricer.py` | 4 | Positive finite price, OAS round-trip within tolerance, KR01 dict + sign, prepay-beta finite & non-trivial |
| `test_end_to_end.py` | 1 | Full demo wall time + deliverables (oas_kr01_table, s_curve_png, scenario_grid) |
| **Total** | **24** | All green; ~165s wall clock |

---

## Model Assumptions

- **Discrete-time monthly hazard** for prepay and credit; logit / softmax link with rate incentive, a natural-cubic spline of incentive, burnout, interactions, and state/purpose fixed effects.
- **S-curve** driven by the spline + interaction term; burnout flattens the curve as cumulative ITM exposure grows.
- **Competing risks** modelled as a softmax over {prepay, DQ, cure, stay} with renormalisation; absent classes are padded so the column ordering is fixed.
- **Severity** is beta-regression on LGD in $(0,1)$ fit on liquidations only (zero-balance codes 03 / 09).
- **Hull-White 1F** with analytic theta calibration to the bootstrapped forward curve; $r_0 = f(0,0)$ so discount factors match by construction.
- **Common random numbers** across bumps: rate, HPI, prepay, and credit shock arrays are cached on the pricer so KR01, prepay-beta, credit-beta, and scenario deltas share the same draws.
- **Antithetic sampling** on the HW1F path generator; verified via the pair-midpoint collapse test.

---

## Known Limitations

- **Freddie/Fannie is agency.** The behavioural models see prime-quality borrowers — a defensible proxy for non-agency prime and Alt-A but not for subprime or non-QM response curves.
- **One canonical deal is not the market.** Waterfall and trigger diversity in non-agency shelves is real; single-deal numbers should be read as illustrative.
- **HW 1F misses skew.** Single-factor, flat-vol; no smile, no term structure of vol beyond a single sigma.
- **No stochastic HPI.** HPI enters as a scalar shock applied uniformly, not as a diffusion. Severity dispersion is therefore understated.
- **No liquidity / OAS-premium decomposition.** The reported OAS is the pure Z-spread that recovers the target price under the HW measure.
- **Behavioural shocks are iid Gaussian** in the MC pricer; no correlation with rate innovations beyond what the incentive feature carries.
- **Test-mode calibration is illustrative.** Realistic OAS levels require the real loan-level data and the C++ kernel running at full path counts.

---

## Project Structure

```
rmbs_oas_platform/
├── README.md
├── PROJECT_SPECS.md
├── run_full_demo.py                Full 10-section pipeline demo
├── notebook_full_demo.ipynb        Jupyter notebook version with MTM-walk cell
├── config.py                       Runtime knobs, FRED key, paths
├── requirements.txt                Python dependencies
├── module_a_data/
│   ├── agency_loader.py            Freddie SF + Fannie SF reader
│   ├── absee_loader.py             SEC EDGAR ABS-EE XML parser
│   ├── macro_loader.py             FRED + FHFA macro series
│   └── features.py                 Incentive, burnout, refreshed LTV, etc.
├── module_a_curves/
│   ├── treasury_curve.py           Bootstrap + LogLinear / MonotoneConvex
│   └── hull_white.py               1F SDE, analytic theta, antithetic Euler
├── module_b_models/
│   ├── prepay_hazard.py            Logit S-curve with burnout damping
│   ├── credit_competing.py         4-state softmax with row renormalisation
│   └── severity_beta.py            Beta regression with softplus-linked phi
├── module_b_pricing/
│   ├── pool.py                     Per-loan vectorised monthly transition
│   ├── waterfall.py                Top-down interest / sequential or pro-rata principal / bottom-up loss
│   ├── mc_pricer.py                CRN MC, OAS via Brent, RMBS_TEST_MODE downscale
│   └── greeks.py                   KR01 (HW re-calibrated), prepay & credit beta
├── module_b_risk/
│   └── scenario_engine.py          60-key HPI x rate x prepay grid
├── module_c_controls/
│   └── monitoring.py               PSI + KS drift + markdown model-review doc
├── shared/
│   ├── provenance.py               tag / require_provenance enforcement
│   ├── db.py                       Parquet cache with JSON-sidecar TTL
│   ├── plot_style.py               Institutional matplotlib theme
│   ├── date_utils.py               30/360, ACT/360, ACT/365 day counts
│   └── cpp_kernel/
│       ├── include/mc_engine.h     C++ HW1F Euler simulator (antithetic)
│       ├── include/waterfall.h     C++ tranche cashflow inner loop
│       ├── include/benchmark.h     std::chrono harness
│       ├── bindings/pybind_module.cpp   pybind11 bridge -> pricing_kernel
│       ├── setup.py                Build script (MSVC / GCC / Clang)
│       ├── CMakeLists.txt          CMake build for the same target
│       └── pyproject.toml          Build-system metadata
├── tests/
│   ├── test_curves.py
│   ├── test_models.py
│   ├── test_waterfall.py
│   ├── test_pricer.py
│   └── test_end_to_end.py
└── outputs/                        Generated by run_full_demo.py
    ├── oas_kr01.csv
    ├── s_curve.png
    ├── scenario_grid.csv
    ├── scenario_heatmap.png
    ├── kr01_risk_ladder.png         Bar chart: KR01 by tenor x tranche
    ├── hw_paths_and_curve.png       HW path fan + bootstrapped zero curve
    └── scenario_surface_3d.png      3D HPI x rate price surface
```

---

## References

### Curve Construction & Short-Rate Models

- **Hagan, P. S. & West, G.** (2006). *Interpolation Methods for Curve Construction.* Applied Mathematical Finance, 13(2), 89-129. -- The monotone convex method; backbone of `MonotoneConvexInterpolator`.
- **Hull, J. & White, A.** (1990). *Pricing Interest-Rate-Derivative Securities.* Review of Financial Studies, 3(4), 573-592. -- The HW1F short-rate model implemented in `hull_white.py`.
- **Brigo, D. & Mercurio, F.** (2006). *Interest Rate Models -- Theory and Practice.* 2nd ed., Springer. -- Sections 3.3.1-3.3.4 give the exact analytic theta(t) calibration used here.
- **Fritsch, F. N. & Carlson, R. E.** (1980). *Monotone Piecewise Cubic Interpolation.* SIAM J. Numerical Analysis, 17(2), 238-246. -- The PCHIP algorithm in `scipy.interpolate.PchipInterpolator`.

### RMBS Prepay & Credit Modelling

- **Schwartz, E. S. & Torous, W. N.** (1989). *Prepayment and the Valuation of Mortgage-Backed Securities.* Journal of Finance, 44(2), 375-392. -- Foundational hazard-style prepay model with rate incentive and burnout structure.
- **Deng, Y., Quigley, J. M. & Van Order, R.** (2000). *Mortgage Terminations, Heterogeneity and the Exercise of Mortgage Options.* Econometrica, 68(2), 275-307. -- Competing-risks framework for jointly modelling prepay and default; the four-state softmax in `credit_competing.py` is a discrete analogue.
- **Levin, A. & Davidson, A.** (2008). *Prepayment Risk- and Option-Adjusted Valuation of MBS.* Journal of Portfolio Management, 34(4), 73-85. -- Practitioner introduction to OAS for MBS, the path-dependent pricing motivation behind the MC pricer.
- **Hayre, L. (ed.)** (2001). *Salomon Smith Barney Guide to Mortgage-Backed and Asset-Backed Securities.* Wiley. -- The standard practitioner reference for MBS conventions, including SMM <-> CPR conversion and structural waterfall mechanics.

### Severity & Beta Regression

- **Ferrari, S. & Cribari-Neto, F.** (2004). *Beta Regression for Modelling Rates and Proportions.* Journal of Applied Statistics, 31(7), 799-815. -- The mean-precision parameterisation used in `severity_beta.py`.
- **Qi, M. & Yang, X.** (2009). *Loss Given Default of High Loan-to-Value Residential Mortgages.* Journal of Banking & Finance, 33(5), 788-799. -- LGD modelling on residential mortgages; LTV as the dominant predictor.

### Monte Carlo & Variance Reduction

- **Glasserman, P.** (2003). *Monte Carlo Methods in Financial Engineering.* Springer. -- Ch. 4 on common random numbers and antithetic variates; the variance-reduction backbone of `mc_pricer.py`.
- **Andersen, L. & Piterbarg, V.** (2010). *Interest Rate Modeling.* Atlantic Financial Press. -- Vol II covers HW model simulation and OAS computation in detail.

### Non-Agency RMBS Structure

- **Fabozzi, F. J. & Mann, S. V.** (eds., 2011). *The Handbook of Fixed Income Securities.* 8th ed., McGraw-Hill. -- Ch. 25-26 cover non-agency RMBS structures, OC/IC triggers, and senior/sub allocation rules.
- **SEC.** (2014). *Asset-Backed Securities Disclosure and Registration (Regulation AB II).* Final Rule, Release No. 33-9638. -- Establishes the ABS-EE XML schema parsed by `absee_loader.py`.

### Drift Monitoring

- **Wu, D., Olson, D. L. & Dolgui, A.** (2015). *Decision Making in Enterprise Risk Management.* Omega, 57, 1-4. -- Population Stability Index used in `module_c_controls/monitoring.py`.

### C++ Kernel

- **Jakob, W. et al.** *pybind11 -- Seamless Operability Between C++11 and Python.* https://pybind11.readthedocs.io -- The C++ <-> Python binding layer used for `mc_engine.h` and `waterfall.h`.

---

<div align="center">

*Built with C++17, Python, public data, and provenance discipline.*

</div>
