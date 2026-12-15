# Methodology

## 0. Overview

| Part | Component | Input | Output |
|---|---|---|---|
| I | Yield curve construction | Treasury par yields on the trade date | Discount factors, zero and forward rates at any maturity |
| II | Hull-White model and calibration | Yield curve, swaption volatilities | Calibrated mean reversion and volatility |
| III | Callable bond pricing | Hull-White model, bond terms, market prices | Price, OAS, duration, convexity (tree, PDE, Monte Carlo) |
| IV | Mortgage pass-through OAS | Hull-White model, pool data, TBA price | Fair price, pay-up, OAS, risk measures |

**Notation.** Time is measured in years from the trade date T = 2026-11-23. Rates are continuously compounded.

| Symbol | Meaning |
|---|---|
| $P(0,T)$ | Discount factor (zero-coupon bond price) |
| $R(0,T)$ | Zero rate, $P(0,T) = e^{-T R(0,T)}$ |
| $TR(0,T)$ | Time-weighted zero rate, $TR(0,T) = T\,R(0,T) = -\ln P(0,T)$ |
| $f(0,T)$ | Instantaneous forward rate, $f(0,T) = \dfrac{d}{dT}\,[T R(0,T)]$ |

## 0.1 Verification and Validation

#### i. Definitions

- **Verification:** is the code a correct implementation of the specification? Done by the developer, mainly through automated tests.
- **Validation:** is the specification itself sound and fit for its purpose? This is the question a model validation team asks.

Verification comes first: if the code does not do what the specification says, judging the design is pointless. Passing tests do not show that the design is right.

#### ii. Verification: three layers of tests

| Layer | What it checks | Example | Where |
|---|---|---|---|
| V1. Property tests | Properties that must hold for any input | Interpolated curve passes through every knot; forward continuous at the cutoff; $\int_0^T f\,du = TR(T)$ | `tests/` |
| V2. Known-answer tests | Agreement with closed forms or known parameters | Tree and PDE prices of a non-callable bond converge to the closed form; calibration recovers a known $\sigma$ from synthetic quotes | `tests/` |
| V3. Real-data checks | Sensible results on the 2026-11-23 data | All 14 input bonds reprice to par; forwards stay positive; a 1 bp bump of one input moves risk mainly at nearby tenors | `tests/`, `results/validation.md` |

#### iii. Validation: four kinds of evidence

| Kind | Question | Where in this project |
|---|---|---|
| Conceptual soundness | Is the design justified by theory, practice and the literature? | Rationale section of each component |
| Benchmarking | Do alternative methods or external sources give similar answers? | Alternatives section of each component; `scripts/compare_*.py`; tree vs PDE vs Monte Carlo; Bloomberg OAS |
| Outcomes analysis | Do model outputs match what actually happened? | Prepayment backtest; leave-one-out valuation of the callable cross-section; price roll-forward accuracy |
| Sensitivity analysis | How much do results move when assumptions change? | Volatility $\sigma$, mean reversion $a$, interpolation cutoff, prepayment S-curve parameters |

#### iv. Evidence and reproduction

- Evidence: `tests/`, `scripts/compare_*.py`, `results/validation.md`, `figures/`.
- Reproduce: `python -m pytest` runs all tests; `python run_all.py` rebuilds every result and regenerates `results/validation.md`.

---

## Part I. Yield Curve Construction

### 1.1 Market data

- **Source:** U.S. Treasury, Daily Treasury Par Yield Curve Rates (treasury.gov), close of 2026-11-23.
- **Tenors (14):** 1M, 1.5M, 2M, 3M, 4M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 20Y, 30Y.
- **Units:** bond-equivalent (semiannual) par yields. They are par yields, not zero rates, so they must be bootstrapped before use.
- **Files:** raw data in `data/raw/treasury/`; the trade-date curve in `data/processed/par_yields_2026-11-23.csv`, produced by `scripts/load_par_yields.py`. Only data published on or before the trade date is used.

### 1.2 Bootstrap

*To be written.*

### 1.3 Interpolation

Code: `src/hwoas/curve/interpolation.py` (`TRInterpolator`). Comparison of alternatives: `scripts/compare_interpolation.py`.

#### i. Purpose

Turn the 14 bootstrapped knots into a continuous curve, so that discount factors and forward rates can be read at any maturity: for example at coupon dates between knots during the bootstrap, and on every time step of the Hull-White tree, PDE grid and Monte Carlo paths.

#### ii. Overview

Interpolation is applied to the time-weighted zero rate $TR(0,T)$. Up to a cutoff (3 years) the knots are joined linearly in $TR$; beyond it a cubic spline in $TR$ is used. The spline is clamped at the cutoff and natural at the last knot. This follows the scheme in the FixedIncome2025 course notes (Ch. 5), with end conditions chosen so that the forward curve has no artificial jump at the cutoff and does not bend away at 30Y.

#### iii. Data

- Knots $(T_i, TR_i)$, $i = 1,\dots,14$, from the bootstrap (Section 1.2).
- Cutoff in years, set in `config.yaml` (`curve.cutoff_years`, default 3.0). It must be one of the knots.

#### iv. Specification

| Region | Rule | Implied forward $f(0,T)$ |
|---|---|---|
| $T < T_1$ | Flat zero rate: $TR(T) = T \cdot TR_1 / T_1$ | Constant |
| $T_1 \le T \le T_c$ | Linear in $TR$ between knots | Piecewise constant (right-continuous at knots) |
| $T_c < T \le T_n$ | Cubic spline in $TR$ on the knots $T_c,\dots,T_n$ | Smooth (piecewise quadratic) |
| $T > T_n$ | Flat forward: $TR$ grows linearly with the slope at $T_n$ | Constant |

Spline end conditions, where $T_c$ is the cutoff and $T_n = 30$Y:

- **Clamped at $T_c$:** $s'(T_c)$ equals the slope of the last linear segment, $\dfrac{TR_c - TR_{c-1}}{T_c - T_{c-1}}$.
- **Natural at $T_n$:** $s''(T_n) = 0$, which is $f'(0,T_n) = 0$.

Forward rates are computed exactly from the interpolant (segment slopes and the spline's first derivative), not by finite differences.

#### v. Rationale

- **Interpolate $TR$, not $R$ or $P$.** The forward rate is the derivative of $TR$, so the shape of the forward curve is controlled directly.
- **Linear in $TR$ at the short end.** The forward rate is the short rate the market expects at time $T$. The policy rate changes only at FOMC meetings, so expected short rates are constant between meetings. Linear $TR$ gives exactly this piecewise-constant forward curve.
- **Spline beyond the cutoff.** The FOMC schedule is not known several years ahead, so there is no reason for steps; a smooth forward curve is the natural choice. Smoothness also matters for the Hull-White drift $\theta(t)$, which depends on $f(0,t)$.
- **Clamped at the cutoff.** The 3-year cutoff is a modeling choice, not a market event, so the forward curve should not jump there. Clamping fixes the spline slope at the cutoff to the slope of the last linear segment, which keeps $f(0,T)$ continuous.
- **Natural at 30Y.** The market gives no information beyond 30 years. A natural end makes the forward curve flat at 30Y, a neutral assumption, instead of following whatever trend the last cubic piece happens to have.
- **Cutoff at 3 years.** The course notes put the cutoff "around 3Y" and call it "more of an art than science". It is kept as a parameter so its effect can be tested (see vi).

#### vi. Alternatives

Four variants were compared on the 2026-11-23 curve. Each was bootstrapped separately, so every curve reprices the input bonds under its own interpolation. All variants share the linear short end and differ only in how the spline is built.

| Variant | Spline knots | End conditions | Forward jump at 3Y | Forward at 30Y | Max zero-rate difference vs C |
|---|---|---|---|---|---|
| A (course notes) | All knots | SciPy default (not-a-knot) | 0.8 bp | 3.32% | 7.4 bp |
| B | Knots from 3Y | SciPy default | 11.3 bp | 3.33% | 7.4 bp |
| **C (used)** | Knots from 3Y | Clamped at 3Y, natural at 30Y | 0.0 bp | 4.64% | — |
| D | All knots | Natural at both ends | 0.8 bp | 4.64% | 0.07 bp |

Evidence: `results/interpolation_comparison.csv` and `figures/forward_curve_boundary_conditions.png` (generated by `scripts/compare_interpolation.py` once the bootstrap module is in place).

Why A, B and D were not chosen:

- **A and B (default ends).** The forward rate falls from about 6% at 20Y to about 3.3% at 30Y. No market data supports this decline; it comes only from the last cubic piece. Long-end zero rates move by up to 7.4 bp, which feeds directly into the 30-year MBS cash flows.
- **B (no clamping).** The forward rate jumps by 11.3 bp at the 3-year cutoff.
- **A and D (spline through all knots).** The jump at 3Y is small (0.8 bp) only because the spline happens to see the 2Y knot. It is not guaranteed: with a 2-year cutoff, A jumps by 6.7 bp, while C stays at zero. D gives almost the same curve as C (0.07 bp), but C guarantees continuity by construction and keeps the long end independent of short-dated bills.

**Relation to the literature and practice.** Hagan and West (2006) survey interpolation methods used in practice. They treat linear interpolation in $TR$ as a stable baseline, and note that cubic splines keep forwards continuous but can bulge on sparse bond curves and are not local. The U.S. Treasury builds its official par yield curve with a monotone convex method (since December 2021). The Federal Reserve's research curve (Gürkaynak, Sack and Wright, 2007) instead fits a smooth Svensson curve that is not required to reprice every bond; that approach suits research, not pricing.

**Which choice matters more.** Two one-factor-at-a-time comparisons, each against method C with a 3Y cutoff and using the same metric: the maximum absolute zero-rate difference over 0–30Y, and the maturity where it occurs.

| Change | Held fixed | Max zero-rate change | At maturity |
|---|---|---|---|
| End conditions: default → clamped + natural (B vs C) | Cutoff = 3Y | 7.4 bp | 25.5Y |
| Cutoff: 3Y → 2Y | Clamped + natural | 0.9 bp | 2.3Y |
| Cutoff: 3Y → 5Y | Clamped + natural | 0.6 bp | 4.2Y |

The end conditions matter about eight times more than the cutoff, and their effect sits at the long end; the cutoff only changes the curve near itself. Because the two choices act on different parts of the curve, interactions between them should be small, so one-factor-at-a-time testing is sufficient. Sources: `results/interpolation_comparison.csv` and `results/cutoff_sensitivity.csv` (`--cutoffs 2 3 5`). *Provisional: computed with a temporary bootstrap; to be confirmed once `bootstrap.py` is in place.*

#### vii. Assumptions and Limitations

- **Hump in the long-end forward.** The forward curve peaks at about 6.2% near 15–16Y in all four variants. The cause is in the data (the 20Y par yield of 5.33% is above the 30Y yield of 5.29%), but with only six knots beyond 3Y the spline amplifies it, as Hagan and West warn for sparse bond curves.
- **Locality.** Splines with clamped or natural ends are not local: bumping one knot moves the curve at distant maturities. Key-rate durations (Parts III and IV) may therefore show small sensitivities at unrelated tenors.
- **Cutoff is a judgment call.** 3 years is not derived from data. Moving the cutoff to 2Y or 5Y changes zero rates by at most 0.9 bp, and only near the cutoff (see vi; provisional). Its effect on forward rates, which the Hull-White drift depends on, is still to be checked.
- **Knots are not FOMC dates.** The short-end steps occur at the Treasury tenors, not at actual meeting dates, so they only approximate the expected policy path.
- **Rates within the first month are held constant.** Before the first knot (1M) the zero rate, and hence the forward rate, is held at the 1M level (4.16% on 2026-11-23). This sets the starting short rate of the Hull-White tree and PDE. It assumes no change in the expected policy rate within the first month; the overnight rate is not used as a knot because it sits on a different curve from Treasury bills. Neither product has cash flows in the first month, so the effect on prices is negligible.
- **Possible extension.** A monotone convex interpolation (the Treasury's own method) as a benchmark, to measure how much of the long-end hump comes from the spline.

#### viii. Testing

`tests/test_interpolation.py` (21 tests) checks:

| Property | Test |
|---|---|
| Curve passes through every knot | `test_passes_through_knots` |
| Linear between short-end knots | `test_linear_between_short_end_knots` |
| Piecewise-constant forwards at the short end | `test_short_end_forward_is_piecewise_constant` |
| No forward jump at the cutoff | `test_forward_continuous_at_cutoff` |
| Forward flat at the last knot | `test_forward_flat_at_last_knot` |
| $\int_0^T f(0,u)\,du = TR(0,T)$, inside and outside the knots | `test_forward_integrates_to_tr` |
| Flat zero rate before the first knot; flat forward after the last | `test_left_extrapolation_keeps_zero_rate_flat`, `test_right_extrapolation_keeps_forward_flat` |
| Linear everywhere when no cutoff is given | `test_no_cutoff_means_linear_everywhere` |
| Invalid inputs are rejected | `test_bad_inputs_raise` |

The test knots use the project's 14 Treasury tenors with simple synthetic rates: these tests check mathematical properties, not the market curve. Curve-level tests on the 2026-11-23 data (repricing of all 14 bonds, positive forwards, locality under a 1 bp bump of each input) belong to the bootstrap tests.

---

## Part II. Hull-White Model and Calibration

*To be written.*

## Part III. Callable Bond Pricing

*To be written.*

## Part IV. Mortgage Pass-Through OAS

*To be written.*

---

## Change log

| Date | Component | Change | Reason |
|---|---|---|---|
| 2026-12-14 | 1.3 Interpolation | Replaced the planned log-linear interpolation on discount factors with linear-plus-cubic-spline interpolation on $TR$; added clamped and natural spline ends; made the cutoff a parameter in `config.yaml` | Follow the course notes' scheme; remove the forward jump at the cutoff and the forward decline at 30Y (Section 1.3 vi) |

## References

- FixedIncome2025 course notes, Ch. 5 "Curve Interpolation". https://fixedincome2025.readthedocs.io
- Hagan, P. and West, G. (2006). Interpolation Methods for Curve Construction. *Applied Mathematical Finance*, 13(2), 89–129.
- Andersen, L. (2007). Discount Curve Construction with Tension Splines. *Review of Derivatives Research*, 10(3), 227–267.
- Gürkaynak, R., Sack, B. and Wright, J. (2007). The U.S. Treasury Yield Curve: 1961 to the Present. *Journal of Monetary Economics*, 54(8), 2291–2304.
- U.S. Department of the Treasury. Treasury Yield Curve Methodology. https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics/treasury-yield-curve-methodology
- Board of Governors of the Federal Reserve System. Supervisory Stress Test Model Documentation (structure of model documentation used here). https://www.federalreserve.gov/supervisionreg/files/operational-risk-model.pdf
- Board of Governors of the Federal Reserve System, FDIC and OCC (2026). SR 26-2: Revised Guidance on Model Risk Management (supersedes SR 11-7). https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm
