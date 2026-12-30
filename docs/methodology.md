# Methodology

## How to read this document

Start with this table. Each row links to a section with the same eight parts: purpose, overview, data, specification, rationale, alternatives, assumptions and limitations, testing.

| Component | What is done | Strongest check | Main limitation, with its effect on the OAS where measured |
|---|---|---|---|
| [Curve: bootstrap](#12-bootstrap) | 25 SOFR OIS quotes solved together by Newton's method; short-end forwards step only on FOMC days | Same method reproduces Bloomberg's discount factors to $7.5 \times 10^{-7}$ up to 20Y | Single short-end forwards are noisy: a 1 bp error in every quote can move one by up to 14.7 bp. The discount factors that price the bond are not amplified this way; replacing two of the quotes moves the OAS by less than 0.01 bp |
| [Curve: interpolation](#13-interpolation) | $TR(0,T)$ linear up to 3Y, cubic spline beyond | Four variants compared; every curve reprices its inputs | The 3Y cutoff is a judgment; cutoffs from 18M to 5Y move the OAS by at most 0.12 bp |
| [Hull-White calibration](#part-ii-hull-white-model-and-calibration) | $a$ = 0.0854 from 12 swaptions near the bond, then $\sigma$ = 131.46 bp from the 8 co-terminal swaptions | Known parameters recovered; $a$ stays in 0.079–0.092 when one expiry or tenor is left out | At-the-money vols only, while the call strike is 50 to 66 bp out of the money. A 1 bp change in all vols moves the OAS by 0.50 bp; skew sizes from other dates imply +0.8 to −4 bp |
| [PDE solver](#crank-nicolson-pde-solver) | Crank-Nicolson with cell averaging and Rannacher steps | OAS of 22.6886 bp from the PDE extrapolated to zero grid size and from quadrature | Both methods share the curve, the parameters and the one-factor model, so their agreement does not test the model. A second factor lowers the OAS by 0.3 to 0.5 bp |
| [Call decision](#call-decision-and-notice-period) | Decided on the notice date, 5 business days before the call date | One call date with notice agrees with a closed form to $1.4 \times 10^{-5}$ per 100 | The issuer is assumed to call optimally; missing half of the optimal calls would add 8.5 bp |
| [OAS definition](#oas-definition-benchmark-and-spread-decomposition), [root finding](#oas-root-finding) | Constant spread over the SOFR short rate, solved by Brent's method | Z-spread and OAS agree with SciPy's root finder | Curve and bond prices are not from the same moment; the 3PM curve raises the OAS by 3.0 bp. Not yet compared with Bloomberg's OAS |
| [Duration](#duration-street-convention-vs-model), [checks](#duration-and-hedge-checks) | Effective duration 1.66 years against 2.60 by yield to worst | Slope of actual on predicted daily price changes 0.93 (standard error 0.15) | 15 daily changes of evaluated prices |
| [Peers](#peer-relative-value), [relative value and hedge](#investor-analysis-ranking-relative-value-and-hedge) | OAS of four FHLB callables; hedge with 1Y, 2Y and 3Y swaps | The bond has the lowest OAS in every case tested | Four bonds on one date; bid–ask ranges overlap |
| [Price from comparable bonds](#pricing-from-comparable-bonds), [checks](#checks-of-the-price-from-comparables) | Line of OAS on moneyness through five bonds: 99.26 against a market mid of 99.38 | Leave-one-out errors inside half the bid–ask spread for all five bonds on 11/23, for 70 of 80 over 16 dates | All prices are BVAL evaluations, not trades |
| [Agency MBS](#part-iv-mortgage-pass-through-oas) | Monte Carlo OAS of the FNCL 6.5 TBA and of low-balance pool CB8012: model pay-up 47.7/32 | Discount factors and swaptions on the paths match closed forms; two standard errors of the pay-up are 0.27/32 | The prepayment level is provisional. Past speed levels move the pay-up by −11 to +11/32, so the gap to the market has no clear sign |

**Status.** All four parts are implemented. The prepayment level of Part IV is provisional. A lattice (tree) is not implemented.

## Numerical methods and where they are

The fourteen methods below are written in this project. The library routines in the last column serve as test benchmarks.

| Method | Used for | Code | Checked against |
|---|---|---|---|
| LU factorization with partial pivoting | Newton and Gauss-Newton steps, least squares, hedge notionals | [`numerics/linalg.py`](../src/hwoas/numerics/linalg.py) | `numpy.linalg.solve` |
| Tridiagonal LU | Cubic spline coefficients; cross-check of the PDE time step | [`numerics/linalg.py`](../src/hwoas/numerics/linalg.py) | `numpy.linalg.solve` |
| Newton's method, one variable | Critical rate in Jamshidian's formula | [`numerics/roots.py`](../src/hwoas/numerics/roots.py) | Indirectly: swaption price against `scipy.integrate.quad` |
| Brent's method | OAS, Z-spread, bond yields | [`numerics/roots.py`](../src/hwoas/numerics/roots.py) | `scipy.optimize.brentq` |
| B-splines, linear and cubic | Curve interpolation | [`numerics/bspline.py`](../src/hwoas/numerics/bspline.py) | SciPy `make_interp_spline`, `BSpline`, `CubicSpline`; `numpy.interp` |
| Least-squares line | Price from comparable bonds | [`numerics/regression.py`](../src/hwoas/numerics/regression.py) | `numpy.polyfit` |
| Newton's method, several variables | Curve bootstrap: 25 quotes at once | [`curve/bootstrap.py`](../src/hwoas/curve/bootstrap.py) | `scipy.optimize.root`; Bloomberg discount factors |
| Gauss-Newton | Calibration of $a$ and $\sigma$ | [`model/calibration.py`](../src/hwoas/model/calibration.py) | `scipy.optimize.least_squares`; known parameters recovered |
| Bilinear interpolation | Swaption volatilities between quoted points | [`marketdata/vols.py`](../src/hwoas/marketdata/vols.py) | Quoted values returned at the grid points only |
| Crank-Nicolson finite differences | Price of the callable bond | [`pricing/pde.py`](../src/hwoas/pricing/pde.py) | Closed forms; the quadrature below |
| Trapezoidal rule | Second price of the callable bond, by backward induction (check only) | [`pricing/quadrature.py`](../src/hwoas/pricing/quadrature.py) | The PDE; discounted cash flows without the call |
| Exact simulation of the short rate and its integral | MBS rate paths | [`mbs/rates.py`](../src/hwoas/mbs/rates.py) | Closed-form discount factors and swaptions |
| Brownian bridge | Order of the Sobol normals on MBS paths | [`mbs/rates.py`](../src/hwoas/mbs/rates.py) | Orthogonality |
| Cholesky factorization | Two-factor model and quadrature (check only) | [`model/gaussian.py`](../src/hwoas/model/gaussian.py) | `numpy.linalg.cholesky` |

Five library routines are called directly by the code in `src/hwoas/`: `scipy.stats.qmc.Sobol` (scrambled Sobol points) and `scipy.special.ndtri` (inverse normal distribution) for the MBS paths, `scipy.linalg.solve_banded` (the tridiagonal system of each PDE time step), `scipy.special.ndtr` (normal distribution function, in the option formulas) and `numpy.interp` (linear interpolation, in the cell averaging of the PDE and in the key-rate bumps). NumPy is used for array operations throughout.

---

## 0. Overview

| Part | Component | Input | Output |
|---|---|---|---|
| I | Yield curve construction | SOFR OIS swap quotes on the trade date | Discount factors, zero and forward rates at any maturity |
| II | Hull-White model and calibration | Yield curve, swaption volatilities | Calibrated mean reversion and volatility |
| III | Callable bond pricing | Hull-White model, bond terms, market prices | Price, OAS, duration, convexity (PDE; checked by quadrature) |
| IV | Mortgage pass-through OAS | Hull-White model, pool data, TBA price, loan-level prepayments | Pay-up, OAS gap, risk measures (Monte Carlo) |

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
| V2. Known-answer tests | Agreement with closed forms or known parameters | PDE prices of a non-callable bond converge to the closed form; calibration recovers a known $\sigma$ from synthetic quotes | `tests/` |
| V3. Real-data checks | Sensible results on the 2026-11-23 data | Every curve instrument reprices to its quote; forwards stay positive; the curve's sensitivity to each quote agrees with bump-and-rebuild | `tests/`, `results/validation.md` |

#### iii. Validation: four kinds of evidence

| Kind | Question | Where in this project |
|---|---|---|
| Conceptual soundness | Is the design justified by theory, practice and the literature? | Rationale section of each component |
| Benchmarking | Do alternative methods or external sources give similar answers? | Alternatives section of each component; `scripts/checks/compare_*.py`; PDE vs quadrature. Planned: Bloomberg OAS |
| Outcomes analysis | Do model outputs match what actually happened? | Daily price changes against model predictions; leave-one-out valuation of the callable cross-section. Planned: prepayment backtest |
| Sensitivity analysis | How much do results move when assumptions change? | Volatility $\sigma$, mean reversion $a$, interpolation cutoff, call rules, curve timing |

#### iv. Evidence and reproduction

- Evidence: `tests/`, `scripts/checks/compare_*.py`, `results/validation.md`, `figures/`.
- Reproduce: `python -m pytest` runs all tests; `python run_all.py` rebuilds the headline results, `python run_all.py --all` every file in `results/` and `figures/`, and `python run_all.py --check` compares a new run with the stored files. `results/validation.md` is filled in by hand.

---

## Part I. Yield Curve Construction

### 1.1 Market data

- **Curve:** USD SOFR OIS curve, Bloomberg curve 490 (S490), close of 2026-11-23.
- **Instruments of the formal curve:** SOFR OIS par swaps from Bloomberg's default S490 members (bid and ask): 2W, 2M, 4M, 5M, 6M, 8M, 10M, 1Y, then 18M, 2Y–10Y, 12Y, 15Y, 20Y, 25Y, 30Y, 40Y, 50Y. The other seven quotes up to 1Y (1W, 3W, 1M, 3M, 7M, 9M, 11M) are held out as a check (Section 1.2 vi).
- **Comparison only:** 46 published daily SOFR fixings (9/16–11/20/2026); settlement and bid prices of the 3M SOFR futures Sep26 to Sep27; the S490 member set with futures.
- **Units and quotes:** futures as prices (rate = 100 − price); swaps as par rates in percent, used at (bid + ask)/2; SOFR fixings in percent, ACT/360, one day each (a fixing covers weekends and holidays until the next one).
- **Other inputs:** FOMC decision dates from the Federal Reserve; convexity adjustments implied by Bloomberg's member rates (futures curve only); swap conventions from Bloomberg SWPM; Bloomberg's own stripped curves for validation only.
- **Files:** `data/raw/bloomberg/` and `data/raw/fed/`, read by `src/hwoas/marketdata/sofr.py`; file-by-file description in `data/DATA_SOURCES.md`. Only data published on or before the trade date is used. The Sep26 contract's final settlement (12/16/2026) is after the trade date and is not used.
- **Why SOFR, not Treasuries:** see Section 1.2 v. The Treasury par yield curve (`data/raw/treasury/`, `scripts/load_par_yields.py`) is kept only as an optional comparison.

### 1.2 Bootstrap

Code: `src/hwoas/curve/bootstrap.py` (solver), `src/hwoas/curve/instruments.py` (pricing equations and constraints), `src/hwoas/curve/sofr_curve.py` (inputs, knots and constraints), `scripts/checks/compare_short_end.py` (comparison of short-end constructions), `src/hwoas/dates.py` (calendar and schedules), `src/hwoas/marketdata/sofr.py` (data loading).

#### i. Purpose

Find the discount curve $P(0,T)$ that reprices every curve instrument exactly to its market quote on 2026-11-23. The curve is the input to everything that follows: the Hull-White drift $\theta(t)$, the callable bond and MBS cash-flow discounting, and the OAS.

#### ii. Overview

The curve is the USD SOFR OIS curve (Bloomberg curve 490), built from OIS par swaps at mid:

| Maturity range | Instruments | Knots |
|---|---|---|
| today – 1Y | 8 OIS par swaps: 2W, 2M, 4M, 5M, 6M, 8M, 10M, 1Y | 8 days on which FOMC decisions take effect |
| 18M – 50Y | 17 OIS par swaps: 18M, 2Y–10Y, 12Y, 15Y, 20Y, 25Y, 30Y, 40Y, 50Y | Last accrual date of each swap |

**The short end steps on FOMC days.** The curve assumes that the expected overnight rate changes only on the days FOMC rate decisions take effect. This is a modelling assumption: realized SOFR also moves between meetings, for example with repo funding conditions at month end. The short-end knots are therefore placed on those days (the day after each decision), not at the instrument maturities. Linear interpolation in $TR$ between these knots gives a forward curve that is constant between meetings.

**Eight quotes for eight segments.** The Federal Reserve will not announce a policy decision at the October 26–27, 2027 meeting (press release of November 12, 2026), so there are 8 segments between today and November 18, 2027. Eight OIS quotes determine them exactly. No assumption about the first segment, equal steps or futures convexity is needed.

**Change on 2026-12-25.** Until then the short end used four SR3 futures at their settlement prices, as in the notes' Ch. 12. Section vi shows why it was replaced: the settlement prices do not match the swap quotes, and the mismatch created a 13 bp step. The futures curve is kept as `futures_inputs()` for comparison.

All equations are solved together by Newton's method rather than one at a time; section v explains why.

#### iii. Data

- Bloomberg S490 default members, OIS only (`data/raw/bloomberg/s490_members_ois_default_2026-11-23.xlsx`); swaps at (bid + ask)/2, which equals Bloomberg's curve-side "Mid".
- For the futures curve (comparison): S490 members with futures, SR3 settlement and bid prices on 2026-11-23, SOFR fixings 9/16–11/20/2026 (typed from Bloomberg HP screens).
- FOMC decision dates, `data/raw/fed/fomc_decisions.csv` (Federal Reserve meeting calendar; revised 2027 schedule of 2026-11-12).
- Conventions from Bloomberg SWPM, listed in `data/DATA_SOURCES.md`: spot T+2; fixed leg annual ACT/360; floating leg SOFR compounded daily, annual, ACT/360; Modified Following on accrual and pay dates, rolled backward from maturity; payment 2 business days after accrual end; Federal Reserve (FD) holiday calendar.
- Bloomberg's stripped curves for both member sets (`icvs_s490_stripped_*.csv`) and the SWPM 1Y cash flows, used only for validation.

#### iv. Specification

**Time and unknowns.** $t$ is in years from 2026-11-23, ACT/365. The unknowns are $x_j = TR(0, T_j)$ at the knots $T_j$; between knots $TR$ is interpolated as in Section 1.3, linear up to the 3Y swap knot (11/26/2029) and cubic spline beyond.

**Knots (25).**

| Knots | Dates |
|---|---|
| FOMC effective days (8) | 12/10/2026, 1/28, 3/18, 4/29, 6/10, 7/29, 9/16, 11/18/2027 |
| Swap last accrual dates (17) | 18M, 2Y, 3Y, …, 40Y, 50Y |

**Equations (25).** One per OIS par swap, 8 up to 1Y (`SHORT_OIS`) and 17 from 18M; no constraints:

$$
\begin{aligned}
\frac{\sum_i \left(P(0,s_i)/P(0,e_i) - 1\right) P(0,p_i)}{\sum_i \tau_i P(0,p_i)} &= \text{mid par rate}
\end{aligned}
$$

Here $s_i, e_i, p_i$ are the accrual start, accrual end and payment date of swap period $i$, and $\tau_i$ = days/360.

**Futures curve (comparison only, `futures_inputs`).** Same knots. The 8 short-end equations are:

| Equation | Count | Model side | Market side |
|---|---|---|---|
| SR3 future on $[s, e]$ | 4 | $\dfrac{1}{\tau}\left(G \dfrac{P(0,s)}{P(0,e)} - 1\right)$, $\tau$ = days/360 | $(100 - \text{price})/100 - c$ |
| 1Y OIS par swap | 1 | As above | Mid par rate |
| First segment | 1 | $f$ on [today, 12/10/2026] | Latest SOFR, 3.92% (ACT/360) = 3.974% continuous ACT/365 |
| Equal steps, Mar27 contract | 1 | $f_{3/18} - f_{1/28} = f_{4/29} - f_{3/18}$ | — |
| Equal steps, Jun27 contract | 1 | $f_{6/10} - f_{4/29} = f_{7/29} - f_{6/10}$ | — |

For the Sep26 contract, which is already fixing, $s < 0$: $G = \prod_k (1 + r_k d_k / 360)$ over the published fixings from 9/16 to today, and $P(0,s)$ is replaced by $P(0,0) = 1$. For the other contracts $G = 1$. The convexity adjustments $c$ are those implied by Bloomberg's member rates: Dec26 0.047 bp, Mar27 0.181 bp, Jun27 0.390 bp, Sep26 0. The 11M swap is dropped, because it falls in the same segment as the 1Y swap.

**Solver.** Newton's method on $F(x) = 0$, where $F$ stacks model minus market for the 25 instruments (and the residuals of the linear constraints, if any).

1. Start from a flat curve at the median quote, $x_j = \bar q\, T_j$.
2. Solve $J\,\Delta x = -F$ by LU decomposition with partial pivoting ($PJ = LU$, Doolittle form).
3. If the full step does not reduce $\max|F|$, halve it (at most 30 times).
4. Stop when $\max|F| \le 10^{-13}$, or raise an error after 50 iterations.

The Jacobian is analytic: $J_{ij} = \sum_k \dfrac{\partial R_i}{\partial P(t_k)}\,\bigl(-P(t_k)\bigr)\,w_j(t_k)$, where $w_j(t) = \partial TR(t)/\partial TR_j$ is the interpolant through the unit vector $e_j$ (`TRInterpolator.tr_weights`). This is exact because the interpolant, including the clamped slope at the cutoff, is linear in the knot values. The constraint rows are constant.

**Result on 2026-11-23.** The solver converges in 4 iterations, with $\max|F| = 1.2\times10^{-15}$ and condition number of $J$ = $2.8\times10^3$. The short-end forwards (continuous, ACT/365) are:

| Segment | Forward | Quotes that move it most |
|---|---|---|
| 11/23/26 – 12/10/26 | 3.976% | 2W |
| 12/10/26 – 1/28/27 | 4.241% | 2M |
| 1/28/27 – 3/18/27 | 4.397% | 4M, 2M |
| 3/18/27 – 4/29/27 | 4.529% | 5M, 4M |
| 4/29/27 – 6/10/27 | 4.571% | 6M, 5M |
| 6/10/27 – 7/29/27 | 4.648% | 6M, 8M |
| 7/29/27 – 9/16/27 | 4.657% | 10M, 8M |
| 9/16/27 – 11/18/27 | 4.672% | 1Y, 10M |
| 11/18/27 – 5/25/28 | 4.565% | 18M |

**Replication set-up** (validation only, `replication_inputs`). One knot at each instrument's last date and $TR$ linear everywhere, which is Bloomberg's "Step Forward (Cont)". It is run on both Bloomberg member sets, futures + OIS (with 11M) and OIS only (1W–50Y), with the same instruments and solver.

#### v. Rationale

- **SOFR curve.** Hull-White volatility is calibrated to SOFR swaptions, so the curve and the volatilities come from the same market. The issuer side hedges in the same market: FHLBank Indianapolis (2025 Form 10-K) had USD 17.4 billion of bonds swapped to a floating rate with option-matching swaps, most of its swaps being indexed to SOFR or EFFR. Ron (2000, pp. 2–4) recommends the swap curve as a benchmark for agency debt. A Treasury benchmark is also common: Bloomberg's fixed income indices measure OAS against the Treasury curve (index methodology, p. 55), so an OAS here is not comparable with an index OAS.
- **OIS quotes at the short end, not futures.** All 25 quotes come from one source and one snapshot, they need no convexity adjustment, and OIS at these maturities is actively traded (73.6% of OIS notional reported in the U.S. in 2026 Q1, all currencies, had a tenor up to one year; ISDA, 2026, p. 7). It is also Bloomberg's default S490 member set. The notes and CME prefer futures as the most liquid contract; vi shows why their settlement prices cannot be mixed with these swap quotes.
- **Which eight quotes.** For each choice of 8 of the 15 quotes up to 1Y, the noise amplification is $\max_k \sum_i |\partial f_k / \partial q_i|$, the largest forward error if every quote is wrong by up to 1 bp. The set used has 14.7, the smallest of the 1,459 choices that determine all 8 segments (others tie with it). Taking the last quote that ends in each segment gives 20.3 (`results/short_end_selection.csv`).
- **FOMC knots (notes Ch. 12).** The notes state that the forward is a piecewise constant function with discontinuities at the FOMC meeting dates. CME's Term SOFR benchmark makes the same assumption and also places each jump on the day after the announcement (methodology v1.5.1, pp. 10–11), following Heitfield and Park (2019). Steps at instrument maturities instead put jumps where no policy change can happen. This matters for pricing: the Hull-White drift $\theta(t)$ depends on the slope of $f(0,t)$, so a spurious spike becomes a spurious drift in the tree, the PDE and the Monte Carlo paths.
- **Effective day = decision day + 1.** A decision announced on day $d$ moves the overnight rate from day $d+1$, since it is published at 2 p.m. and the new administered rates apply from the next day. The notes' example puts the step on the meeting date itself; the difference is one day per step.
- **Global Newton instead of the notes' sequential bootstrap.** In the notes' set-up (whole-year tenors, payment on the knot, no spline during the bootstrap), each new instrument adds one knot and the Jacobian is lower triangular, so the sequential bootstrap is forward substitution. `test_lecture_swaps` checks that the Jacobian is lower triangular in that case. Three features of the real data break this structure:
  1. the 2-day payment delay puts the last payment after its own knot, so the floating leg no longer collapses to $1 - P(T)$;
  2. the cubic spline beyond 3Y is global: every long knot moves every long discount factor;
  3. most short swaps end inside an FOMC segment, not on a knot, so neighbouring unknowns are coupled.
  
  The equations and assumptions are the notes'; only the way they are solved changes. Newton's method is not in either set of lecture notes. The reason for solving the quotes and the interpolation together is in Hagan and West (2006, pp. 92–93): interpolating the swap quotes first would decouple the interpolation from the bootstrap, so they iterate over the whole curve until it converges. They use a fixed-point iteration, not Newton. Newton is this project's choice for the same kind of system, because the Jacobian is available exactly and convergence is quadratic; the check is agreement with `scipy.optimize.root` (viii).
- **LU with partial pivoting.** LU and $Ax = b$ come from the numerical analysis lectures of 09/17 and Lecture 10, which use the Crout form ($u_{ii} = 1$) without pivoting. The Doolittle form ($l_{ii} = 1$) is used here; it differs from Crout only by a diagonal scaling and is the standard form for pivoting (Golub and Van Loan, Alg. 3.4.1). Pivoting is kept because the matrix is neither symmetric nor diagonally dominant; the equal-step rows of the futures curve have coefficients like $(1, -2, 1)$ and can put a zero on the diagonal.
- **Analytic Jacobian.** It is exact and needs no extra bootstraps. The notes compute risk by bump-and-revaluate (Ch. 6 and Ch. 12), which is a one-sided finite difference with step 1 bp (numerical analysis Lecture 10, error $O(h)$). It agrees with the analytic sensitivity to 0.5% at 50Y (viii).

#### vi. Alternatives

**Short-end constructions.** Every curve below reprices its own inputs exactly. $a$ and $\sigma$ are recalibrated for each; OAS at the BVAL mid (`results/short_end_comparison.csv`).

| Curve | Forward 7/29–9/16/27 | Forward 9/16–11/18/27 | Step on 9/16/27 (bp) | OAS (bp) |
|---|---|---|---|---|
| **8 OIS, FOMC knots (used)** | 4.657 | 4.672 | 1.5 | **22.67** |
| SR3 futures at settlement, FOMC knots (used until 2026-12-25) | 4.631 | 4.764 | 13.3 | 22.92 |
| SR3 futures at the bid, FOMC knots | 4.671 | 4.673 | 0.2 | 22.67 |
| Bloomberg S490 default (OIS only) | 4.658 | 4.660 | 0.2 | 22.67 |
| Bloomberg S490 with futures | 4.622 | 4.753 | 13.1 | 22.87 |

For the two Bloomberg curves, whose knots are at instrument maturities, the forwards are averages over the segment.

**Why the settlement prices were dropped.** Rates in %; the curve-implied rate is the forward on the formal curve plus Bloomberg's convexity adjustment (`results/short_end_futures.csv`):

| Contract | At settlement | At the bid | Implied by the OIS curve | Settlement − curve (bp) | Bid − curve (bp) |
|---|---|---|---|---|---|
| Dec26 | 4.2800 | 4.2875 | 4.2877 | −0.8 | −0.0 |
| Mar27 | 4.5000 | 4.5200 | 4.5198 | −2.0 | 0.0 |
| Jun27 | 4.5850 | 4.6200 | 4.6193 | −3.4 | 0.1 |
| Sep27 (no convexity adjustment available) | 4.5800 | 4.6250 | 4.6026 | −2.3 | 2.2 |

- CME sets the settlement price from trading between 13:59 and 14:00 Chicago time (Special Executive Report 9062, 2022, p. 3), which is 15:00 in New York. The bid of the same day is up to 4.5 bp away from it, far more than a bid–ask spread, so the two are prices at different times.
- The three bids that overlap the OIS quotes agree with the OIS curve to 0.1 bp; the settlement prices do not. The most likely explanation of the 13 bp step is therefore a timing mismatch between the futures settlement and the swap quotes, not a market basis. Heitfield and Park (2019, p. 7) name timing as a source of transitory futures–OIS differences. The screens do not show the time of the bid, so this remains an inference.
- The mismatch was amplified: with the 1Y rate fixed, too low a rate over the futures' 10 months must be made up in the last 63 days.

**Held-out quotes.** The seven OIS quotes up to 1Y that are not inputs, priced on the formal curve (`results/short_end_held_out.csv`):

| Quote | 1W | 3W | 1M | 3M | 7M | 9M | 11M |
|---|---|---|---|---|---|---|---|
| Error (bp) | −0.44 | 0.48 | 0.47 | −0.01 | 0.05 | 0.02 | −0.02 |
| Half bid–ask (bp) | 1.00 | 0.24 | 0.32 | 0.31 | 0.26 | 0.27 | 0.30 |

Five of the seven are inside half the bid–ask spread; 3W and 1M are not, and both end around the FOMC day of 12/10 and before year end. The first segment, 3.976%, also agrees with the latest SOFR fixing, 3.974%, which is not an input. This supports the FOMC-step assumption, with one reservation: short OIS quotes may themselves be produced from meeting-date curves, so the check is not fully independent.

**Counter-evidence.** Skov and Skovmand (2021, p. 11) obtain nearly the same term rates from a smooth three-factor model without FOMC jumps, so the steps are a convenient and standard choice, not the only one that fits.

**Other solution methods.**

| Method | Status |
|---|---|
| Sequential closed-form bootstrap (notes) | Not applicable to the real conventions (v); reproduced exactly in the notes' set-up as a test |
| Sequential bootstrap with an outer iteration for the spline (QuantLib-style) | Same solution, more code paths; no advantage here |
| Finite-difference Jacobian | Used only in tests; truncation error and one extra bootstrap per knot per iteration |
| Least-squares fit, quotes not repriced exactly (Svensson, smoothing splines) | Rejected: a pricing curve must reprice its inputs; suits research curves (Gürkaynak, Sack and Wright, 2007) |
| `scipy.optimize.root` | Test benchmark only; agrees to $10^{-11}$ |

#### vii. Assumptions and Limitations

- **Noise in single forwards.** The forwards between meetings are differences of nearby quotes, so an error of 1 bp in every quote can move one of them by up to 14.7 bp. The discount factors at the quoted maturities, which price the bond, are not amplified in this way. Replacing 4M and 10M by 3M and 9M moves the OAS by less than 0.01 bp.
- **Timing explanation not confirmed.** The time of the futures bid and of the swap quotes is not on the screens (vi).
- **Departure from the notes.** The notes' Ch. 12 build the short end from futures. The method (FOMC steps, linear $TR$) is unchanged; only the instruments differ. The futures curve is still built and tested.
- **No FOMC steps beyond 11/18/2027.** After the last modeled decision, the forward is constant up to the 18M knot (5/25/2028) and then follows the linear-then-spline interpolation of Section 1.3. The steps at the 18M, 2Y and 3Y knots are swap maturities, not policy dates. The January 2028 meeting date is already published but is not used, because no quote separates the rates before and after it. CME likewise allows no jumps more than 18 months ahead (methodology p. 14).
- **Conventions not modeled.** Projected floating legs ignore the 1-day rate cut-off. Its effect is zero while the forward is constant over the last two days of a period, which holds for all periods except those that end on a knot.
- **Holiday calendar.** The Federal Reserve calendar is generated by rule. Future changes to holidays (new holidays, one-off closures) are not known.

#### viii. Testing

`tests/test_bootstrap.py` (19 tests), `tests/test_instruments.py` (7), `tests/test_dates.py` (7), and 5 LU tests in `tests/test_linalg.py`.

| Check | Result | Test |
|---|---|---|
| **V2, notes Ch. 12 swaps:** $P(0,1) = 0.96511029763$, $R(0,1) = 3.551289\%$, $P(0,2) = 0.93542$ | Exact to the printed digits | `test_lecture_swaps` |
| **V2, notes Ch. 12 futures** with FOMC steps, overnight rate and equal steps | $f_1 = 3.889\%$; $f_2$–$f_4$ within 0.004 bp. The notes round $f_1$ before computing $f_2$; with $f_1$ fixed at 3.889%, $f_2$–$f_4$ match to all printed digits | `test_lecture_futures_forwards`, `test_lecture_futures_with_rounded_f1_exact` |
| Notes' set-up gives a lower-triangular Jacobian (sequential bootstrap = forward substitution) | Upper triangle exactly zero | `test_lecture_swaps` |
| Analytic Jacobian vs central finite differences, with linear and spline interpolation | Agree to $10^{-7}$ relative | `test_analytic_jacobian_matches_finite_differences` |
| Newton converges quadratically | 4 iterations: $5.2\times10^{-3}$, $3.3\times10^{-4}$, $4.8\times10^{-6}$, $1.2\times10^{-9}$, $1.2\times10^{-15}$ | `test_newton_converges_quadratically` |
| Newton vs `scipy.optimize.root` (benchmark) | Same knots to $10^{-11}$ | `test_newton_matches_scipy_root` |
| LU with partial pivoting vs `numpy.linalg.solve`; zero leading pivot; $PA = LU$; singular matrix raises | Agree to $10^{-12}$ | `tests/test_linalg.py` |
| Instrument gradients vs finite differences | Agree to $10^{-7}$ relative | `test_future_gradients`, `test_swap_gradient_with_payment_delay` |
| Sep26 contract: realized SOFR + 96.0650 → stub 3.98831% (Bloomberg 3.98829%), $P(12/16) = 0.997458$ | Within $3\times10^{-7}$ | `test_sep26_contract_reproduces_bloomberg_stub` |
| Dates: holidays, Modified Following, SWPM 1Y and 2Y schedules (366 and 367 days, pay 11/30/2027 and 11/29/2028), 18M front stub | Exact | `tests/test_dates.py` |
| **Replication:** all 23 + 32 Bloomberg knot dates | Exact | `test_knot_dates_match_bloomberg` |
| **Replication:** discount factors vs Bloomberg ICVS, both member sets | $\le 7.5\times10^{-7}$ up to 20Y (screen rounding $5\times10^{-7}$); 25Y–50Y up to $3.5\times10^{-6}$ (zero rate 0.005 bp), systematic and growing with maturity, cause not found | `test_replicates_bloomberg_discount_factors` |
| **Replication:** SWPM 1Y discount factors 0.999782, 0.955066, 0.913033 | First two exact; third 0.913036 | `test_replicates_swpm_1y_discount_factors` |
| **V3:** every input of the formal curve repriced | $\max|F| < 10^{-12}$ | `test_formal_reprices_every_input` |
| **V3:** forwards positive; no jump at the 3Y knot | Minimum 2.52% (near 50Y); jump $< 10^{-12}$ | `test_formal_forwards_positive_and_smooth_at_3y` |
| **V3:** forwards constant between FOMC days | Exact | `test_formal_forwards_step_only_on_fomc_days` |
| **V3:** seven OIS quotes held out of the fit | Largest error 0.48 bp; 0.05 bp from 3M on | `test_formal_prices_held_out_ois` |
| **V3:** first segment vs the latest SOFR fixing (not an input) | 3.976% vs 3.974% | `test_formal_first_segment_agrees_with_latest_sofr` |
| **Comparison:** futures curve reprices its inputs, keeps its three assumptions and its earlier forwards | Exact; to the printed digits | `test_futures_curve_assumptions_and_v1_forwards` |
| **V3:** $\partial TR/\partial q = J^{-1}$ vs rebuilding the curve | Central difference ($h = 10^{-6}$): $10^{-7}$ relative. Notes' one-sided 1 bp bump: within 1%, worst 0.5% at 50Y, the $O(h)$ truncation error of a one-sided difference | `test_quote_sensitivity_matches_bump_and_rebuild` |

What was tried for the 25Y–50Y replication gap: removing the payment delay and observing Saturday holidays on Fridays. Neither removes it. The gap is below 0.006 bp in zero rate and does not affect any conclusion.

**References for this section** (full entries in References):

- Keogh (2024), "Bootstrapping a SOFR curve": OIS par swap pricing condition and the sequential closed-form bootstrap when every payment date is a curve node.
- FixedIncome2025 notes, Ch. 12: FOMC-step forwards; the futures curve kept for comparison (overnight rate for the first segment, equal-step assumption); Ch. 6: bump-and-revaluate.
- CME Term SOFR methodology (2026), Heitfield and Park (2019): FOMC-step forwards in practice; CME SER 9062 (2022): settlement window.
- Skov and Skovmand (2021), Ron (2000), ISDA (2026), FHLBank Indianapolis (2026), Bloomberg index methodology: see v and vi.
- Federal Reserve press release of 2026-11-12: revised 2027 FOMC schedule (no policy decision at the October 26–27 meeting).
- Hagan and West (2006), pp. 92–93: solving the quotes and the interpolation together.
- Golub and Van Loan (2013), Section 3.4: Gaussian elimination with partial pivoting.

### 1.3 Interpolation

Code: `src/hwoas/curve/interpolation.py` (`TRInterpolator`). Comparison of alternatives: `scripts/checks/compare_interpolation.py`.

#### i. Purpose

Turn the 25 bootstrapped knots into a continuous curve, so that discount factors and forward rates can be read at any maturity: for example at coupon dates between knots during the bootstrap, and on every time step of the Hull-White tree, PDE grid and Monte Carlo paths.

#### ii. Overview

Interpolation is applied to the time-weighted zero rate $TR(0,T)$. Up to a cutoff (3 years) the knots are joined by a linear spline in $TR$, built as a degree-1 B-spline; beyond it a cubic spline in $TR$ is used, built as a cubic B-spline. Both use the same Cox–de Boor basis and differ only in degree. The spline is clamped at the cutoff and natural at the last knot. This follows the scheme in the FixedIncome2025 course notes (Ch. 5), with end conditions chosen so that the forward curve has no artificial jump at the cutoff and does not bend away at 50Y.

#### iii. Data

- Knots $(T_i, TR_i)$, $i = 1,\dots,25$, from the bootstrap (Section 1.2): 8 FOMC effective days up to 11/18/2027, then the 18M–50Y swap dates.
- Cutoff in years, set in `config.yaml` (`curve.cutoff_years`, default 3.0). It must be the tenor of one of the swaps; 3.0 means the 3Y swap knot, 11/26/2029 ($t = 3.011$).

#### iv. Specification

| Region | Rule | Implied forward $f(0,T)$ |
|---|---|---|
| $T < T_1$ | Flat zero rate: $TR(T) = T \cdot TR_1 / T_1$ | Constant |
| $T_1 \le T \le T_c$ | Linear spline (degree-1 B-spline) in $TR$ | Piecewise constant (right-continuous at knots) |
| $T_c < T \le T_n$ | Cubic spline in $TR$ on the knots $T_c,\dots,T_n$ | Smooth (piecewise quadratic) |
| $T > T_n$ | Flat forward: $TR$ grows linearly with the slope at $T_n$ | Constant |

Spline end conditions, where $T_c$ is the cutoff and $T_n$ the 50Y knot:

- **Clamped at $T_c$:** $s'(T_c)$ equals the slope of the last linear segment, $\dfrac{TR_c - TR_{c-1}}{T_c - T_{c-1}}$.
- **Natural at $T_n$:** $s''(T_n) = 0$, which is $f'(0,T_n) = 0$.

Forward rates are computed exactly as the first derivative of the degree-1 and cubic B-splines, not by finite differences.

**Short-end construction** (`hwoas.numerics.bspline`, degree 1). With knots $x_0 = T_1 < \dots < x_c = T_c$ and values $y_j = TR(x_j)$:

- **Knot vector:** the knots with each end repeated twice, $(x_0, x_0, x_1, \dots, x_{c-1}, x_c, x_c)$, giving $c + 1$ hat functions $B_{i,1}$. Up to 3Y: 11 knots (8 FOMC days, 18M, 2Y, 3Y), 11 basis functions.
- **Basis:** the same Cox–de Boor recursion as below with $k = 1$. $B_{i,0}$ is the indicator of $[t_i, t_{i+1})$ (closed only on the last interval), so a point on a knot belongs to the interval on its right.
- **Coefficients:** $B_{i,1}(x_j) = 1$ if $i = j$ and $0$ otherwise, so interpolation gives $c_i = y_i$ directly; no linear system is solved.
- **Value and derivative:** on $[x_i, x_{i+1})$, $s(x) = y_i + \dfrac{y_{i+1} - y_i}{x_{i+1} - x_i}(x - x_i)$, the degree-1 interpolating polynomial through the two end points in Newton form. $s'$ is the first divided difference on each interval: a right-continuous step function.

**Long-end construction** (`hwoas.numerics.bspline`, degree 3; `hwoas.numerics.linalg`). With spline knots $x_0 = T_c < \dots < x_m = T_n$ and values $y_j = TR(x_j)$:

- **Knot vector:** the knots with each end repeated four times, $(x_0, x_0, x_0, x_0, x_1, \dots, x_{m-1}, x_m, x_m, x_m, x_m)$, giving $m + 3$ cubic basis functions $B_{i,3}$. For the 3Y–50Y swaps: 15 knots, 21 entries in the knot vector, 17 basis functions.
- **Basis:** Cox–de Boor recursion,
  $B_{i,k}(x) = \dfrac{x - t_i}{t_{i+k} - t_i} B_{i,k-1}(x) + \dfrac{t_{i+k+1} - x}{t_{i+k+1} - t_{i+1}} B_{i+1,k-1}(x)$, with $0/0 := 0$.
  Derivatives: $B'_{i,k} = k\left[\dfrac{B_{i,k-1}}{t_{i+k} - t_i} - \dfrac{B_{i+1,k-1}}{t_{i+k+1} - t_{i+1}}\right]$, applied twice for $B''$.
- **Spline:** $s(x) = \sum_i c_i B_{i,3}(x)$. The $m + 3$ coefficients solve, in this row order,
  $s(x_0) = y_0,\ s'(x_0) = \text{left slope},\ s(x_j) = y_j\ (j = 1,\dots,m-1),\ s''(x_m) = 0,\ s(x_m) = y_m.$
  Each row involves at most three neighbouring basis functions, so the matrix is tridiagonal.
- **Linear solve:** LU decomposition of the tridiagonal matrix without pivoting ($u_0 = d_0$, $l_i = a_i / u_{i-1}$, $u_i = d_i - l_i c_{i-1}$; then $Ly = b$, $Ux = y$), i.e. the Thomas algorithm. A zero pivot raises an error.

#### v. Rationale

- **Interpolate $TR$, not $R$ or $P$.** The forward rate is the derivative of $TR$, so the shape of the forward curve is controlled directly.
- **Linear in $TR$ at the short end.** The forward rate is the short rate the market expects at time $T$. The policy rate changes only at FOMC meetings, so expected short rates are constant between meetings. Linear $TR$ gives exactly this piecewise-constant forward curve. In the literature this is "raw interpolation" (linear in $-\ln P$; Hagan and West, 2006), the most common short-end choice in practice.
- **Linear part built as a degree-1 B-spline.** The whole curve then uses one construction, the Cox–de Boor recursion, with degree 1 before the cutoff and degree 3 after it (numerical analysis lecture of 10/29, which derives the $k = 1$ hat functions; FixedIncome2025 notes 5.27–5.29). The forward rate comes from the same B-spline derivative formula on both sides of the cutoff. The degree-1 case needs no linear solve, so it adds no numerical risk.
- **Spline beyond the cutoff.** The FOMC schedule is not known several years ahead, so there is no reason for steps; a smooth forward curve is the natural choice. Smoothness also matters for the Hull-White drift $\theta(t)$, which depends on $f(0,t)$.
- **Clamped at the cutoff.** The 3-year cutoff is a modeling choice, not a market event, so the forward curve should not jump there. Clamping fixes the spline slope at the cutoff to the slope of the last linear segment, which keeps $f(0,T)$ continuous.
- **Natural at 50Y.** The market gives no information beyond 50 years. A natural end makes the forward curve flat at 50Y, a neutral assumption, instead of following whatever trend the last cubic piece happens to have.
- **B-spline construction.** The B-spline is the spline construction taught in the course (numerical analysis lecture of 10/29; FixedIncome2025 notes 5.26–5.37). It gives the same interpolant as other constructions (see vi); its advantage is that the basis extends directly to fitted (least-squares) curves if the curve is later fitted rather than interpolated.
- **Tridiagonal LU solve.** LU decomposition and solving $Ax = b$ are from the numerical analysis lectures of 09/17 and the finite-difference lecture. LU is used instead of Cholesky because the system is not symmetric. The Crank–Nicolson steps of the PDE lead to systems of the same form; they are solved by SciPy for speed (Part III).
- **Cutoff at 3 years.** The course notes put the cutoff "around 3Y" and call it "more of an art than science". It is kept as a parameter so its effect can be tested (see vi).

#### vi. Alternatives

Four variants were compared on the 2026-11-23 SOFR curve (Section 1.2). Each was bootstrapped separately, so every curve reprices its input instruments under its own interpolation. All variants share the linear short end and differ only in how the spline is built. Differences are measured over 0–50Y.

| Variant | Spline knots | End conditions | Forward jump at 3Y | Forward at 50Y | Max zero-rate difference vs C |
|---|---|---|---|---|---|
| A (course notes) | All knots | SciPy default (not-a-knot) | 1.8 bp | 2.28% | 0.78 bp (at 45.7Y) |
| B | Knots from 3Y | SciPy default | 2.3 bp | 2.28% | 0.78 bp (at 45.7Y) |
| **C (used)** | Knots from 3Y | Clamped at 3Y, natural at 50Y | 0.0 bp | 2.52% | — |
| D | All knots | Natural at both ends | 1.8 bp | 2.52% | 0.09 bp (at 3.4Y) |

Evidence: `results/interpolation_comparison.csv` and `figures/forward_curve_boundary_conditions.png`, generated by `scripts/checks/compare_interpolation.py`.

Variant C is computed with the project's own B-spline code (`hwoas.numerics.bspline`). Variants A, B and D are computed directly with SciPy `CubicSpline` (default not-a-knot ends for A and B, `bc_type="natural"` for D), because they serve only as comparisons and are not used for pricing. All four share the project's linear short end.

Why A, B and D were not chosen:

- **A and B (default ends).** At 50Y the forward rate is still falling, to 2.28%, instead of levelling off at 2.52%. No market data beyond 50Y supports the extra decline; it comes only from the last cubic piece. Zero rates differ from C by up to 0.78 bp, at 45.7Y.
- **B (no clamping).** The forward rate jumps by 2.3 bp at the 3-year cutoff.
- **A and D (spline through all knots).** The forward still jumps at the cutoff, by 1.8 bp at 3Y, 3.4 bp with a 2Y cutoff and 2.6 bp with a 5Y cutoff, while C stays at zero for every cutoff. D gives almost the same long end as C, but C guarantees continuity by construction and keeps the long end independent of the FOMC-day knots.

**How the short end is computed.** The linear spline through given knots is unique, so the forms below give the same function and differ only in how it is written and evaluated.

| Form | How $s(t)$ is evaluated | Course source | Role |
|---|---|---|---|
| **Degree-1 B-spline (used)** | $\sum_i y_i B_{i,1}(t)$, hat functions from Cox–de Boor | Numerical analysis 10/29; FixedIncome2025 notes 5.28 | Production |
| Newton form of $P_1$ on each interval | Locate the interval, then $y_i + y[x_i, x_{i+1}](t - x_i)$ | Numerical analysis 10/01 | Test benchmark |
| Lagrange form of $P_1$ on each interval | $y_i \frac{t - x_{i+1}}{x_i - x_{i+1}} + y_{i+1} \frac{t - x_i}{x_{i+1} - x_i}$ | Numerical analysis 10/01 | Not used: same as the Newton form, and its derivative is less direct |
| `numpy.interp` | Library routine | FixedIncome2025 notes 5.40 | Test benchmark only (was used in production until 2026-12-16) |
| One polynomial through all short-end knots | Degree-8 Lagrange or Newton polynomial | Numerical analysis 10/01 | Rejected: a different function, oscillates between knots and gives no step forwards |

**How the spline is computed.** With the knots and end conditions fixed, the cubic spline is unique, so the methods below give the same curve and differ only in computation. Unknowns and condition number are for the 15 SOFR knots from 3Y to 50Y; the condition number depends only on the knot positions (`test_spline_lu_without_pivoting_is_safe_on_sofr_knots`).

| Method | Unknowns | System | Condition number | Role |
|---|---|---|---|---|
| **B-spline + tridiagonal LU (used)** | 17 B-spline coefficients | Tridiagonal, not symmetric | 46.1 | Production |
| Second derivatives ("moments") + Thomas algorithm | 14 second derivatives | Tridiagonal, symmetric, diagonally dominant | — | Not used; standard textbook alternative |
| All piecewise coefficients (FixedIncome2025 notes 5.25) | 56 coefficients | Dense $56 \times 56$ | — | Independent test benchmark |
| SciPy `CubicSpline` / `make_interp_spline` | — | Banded (SciPy internals) | — | Test benchmark only |

**Relation to the literature and practice.** Hagan and West (2006) survey interpolation methods used in practice. They treat linear interpolation in $TR$ as a stable baseline, and note that cubic splines keep forwards continuous but can bulge on sparse bond curves and are not local. The U.S. Treasury builds its official par yield curve with a monotone convex method (since December 2021). The Federal Reserve's research curve (Gürkaynak, Sack and Wright, 2007) instead fits a smooth Svensson curve that is not required to reprice every bond; that approach suits research, not pricing.

**Which choice matters more.** Two one-factor-at-a-time comparisons, each against method C with a 3Y cutoff and using the same metric: the maximum absolute zero-rate difference over 0–50Y, and the maturity where it occurs.

| Change | Held fixed | Max zero-rate change | At maturity |
|---|---|---|---|
| End conditions: default → clamped + natural (B vs C) | Cutoff = 3Y | 0.78 bp | 45.7Y |
| Cutoff: 3Y → 2Y | Clamped + natural | 0.48 bp | 2.4Y |
| Cutoff: 3Y → 5Y | Clamped + natural | 0.15 bp | 4.5Y |

Both choices are small on the SOFR curve, which has 15 knots beyond 3Y; on the 6-knot Treasury curve used earlier the end conditions moved zero rates by 7.4 bp. The end conditions act at the long end and the cutoff only near itself, so interactions between them should be small and one-factor-at-a-time testing is sufficient. Sources: `results/interpolation_comparison.csv` and `results/cutoff_sensitivity.csv` (`--cutoffs 2 3 5`).

#### vii. Assumptions and Limitations

- **Hump in the long-end forward.** The forward curve peaks at 5.02% near 14Y and falls to 2.52% at 50Y, in all four variants. The cause is in the data: swap rates rise to 4.72% at 20Y and then fall to 4.37% at 50Y. A smooth curve through these quotes must have forwards well below the swap rates at the far end; this is the market's long-end shape, not a spline artifact.
- **Locality.** Splines with clamped or natural ends are not local: bumping one knot moves the curve at distant maturities. Hagan and West (2006, pp. 123, 126) criticize clamped splines for this. The part up to the cutoff is not affected: a 1 bp change in the 5Y, 10Y or 30Y quote leaves the curve up to 3Y, and so the deep-dive bond, unchanged. MBS cash flows beyond 3Y are affected. The B-spline basis functions are local, but the coefficients come from a linear solve that involves every knot, so the interpolant is still global. Key-rate durations (Parts III and IV) may therefore show small sensitivities at unrelated tenors.
- **Cutoff is a judgment call.** 3 years is not derived from data. The FixedIncome2025 notes (5.3) put it at around 3Y and call it a matter of judgment. Heitfield and Park (2019, pp. 8, 11) set no jumps beyond six months and suggest combining the steps with a parametric curve at longer terms; they do not use a cubic spline and name no cutoff that applies here. Moving the cutoff to 2Y or 5Y changes zero rates by at most 0.48 bp, and only near the cutoff (see vi). Forward rates move by up to 12.3 bp (18M), 6.2 bp (2Y) and 2.8 bp (5Y). The OAS of the deep-dive bond is 22.58 bp with an 18M cutoff, 22.55 with 2Y and unchanged at 22.67 with 5Y, because the bond matures in 2.85 years.
- **Rate before the first knot.** Before the first knot (12/10/2026, the day the December FOMC decision takes effect) the forward rate is constant at 3.976% continuous, set by the 2W swap (Section 1.2). This sets the starting short rate of the Hull-White tree and PDE. Neither product has cash flows before 12/10/2026, so the effect on prices is negligible.
- **No pivoting.** The tridiagonal LU solve does not pivot. On the 3Y–50Y SOFR knots every pivot is at least 0.90 times the largest entry of its row and the system is well conditioned (condition number 46.1), checked by `test_spline_lu_without_pivoting_is_safe_on_sofr_knots`; the same check on the Treasury 3–30Y knots gives 0.81 and 24.0 (`test_lu_without_pivoting_is_safe`). Both checks cover the 3Y cutoff only; a 2Y or 5Y cutoff changes the knot set and needs the same check. The dense LU of the bootstrap (Section 1.2) does pivot.
- **Possible extension.** A monotone convex interpolation (the Treasury's own method) as a benchmark, to measure how much of the long-end hump comes from the spline.

#### viii. Testing

`tests/test_interpolation.py` (23 tests) checks:

| Property | Test |
|---|---|
| Curve passes through every knot | `test_passes_through_knots` |
| Linear between short-end knots | `test_linear_between_short_end_knots` |
| Piecewise-constant forwards at the short end | `test_short_end_forward_is_piecewise_constant` |
| Short end equals `numpy.interp` (benchmark) | `test_short_end_matches_np_interp` |
| Short-end forward at a knot equals the slope of the segment on its right | `test_short_end_forward_right_continuous_at_knots` |
| No forward jump at the cutoff | `test_forward_continuous_at_cutoff` |
| Forward flat at the last knot | `test_forward_flat_at_last_knot` |
| $\int_0^T f(0,u)\,du = TR(0,T)$, inside and outside the knots | `test_forward_integrates_to_tr` |
| Flat zero rate before the first knot; flat forward after the last | `test_left_extrapolation_keeps_zero_rate_flat`, `test_right_extrapolation_keeps_forward_flat` |
| Linear everywhere when no cutoff is given | `test_no_cutoff_means_linear_everywhere` |
| Invalid inputs are rejected | `test_bad_inputs_raise` |

`tests/test_bspline.py` (24 tests) checks both degrees, using $T \times$ Treasury par yield from 2026-11-23 as function values: the cubic spline on the 3–30Y tenors and the linear spline on the 1M–3Y tenors. These tests check the spline code, not the SOFR curve.

| Property | Benchmark | Test |
|---|---|---|
| Knot vector and coefficients | SciPy `make_interp_spline` | `test_knots_and_coefficients_match_scipy` |
| Basis functions and their first and second derivatives | SciPy `BSpline` | `test_basis_matches_scipy` |
| Basis sums to 1 and is non-negative | — | `test_basis_partition_of_unity_and_nonnegative` |
| Spline value, first and second derivative | SciPy `CubicSpline` | `test_matches_scipy_cubic_spline` |
| Spline value | Dense $4n \times 4n$ solve (notes 5.25) | `test_matches_direct_piecewise_cubic_solve` |
| Passes through the data; end conditions hold | — | `test_interpolates_and_meets_end_conditions` |
| LU without pivoting is safe: system tridiagonal, every pivot > 0.5 of its row's largest entry, condition number < 100 | `numpy.linalg.cond` (diagnostic) | `test_lu_without_pivoting_is_safe` |
| Undefined outside the data range; two-point case; invalid inputs | SciPy `CubicSpline` (two points) | `test_nan_outside_range`, `test_two_points`, `test_bad_inputs_raise` |
| Degree 1: knot vector, $c_i = y_i$ | — | `test_linear_knots_and_coefficients` |
| Degree 1: hat functions, $B_{i,1}(x_j) = \delta_{ij}$, sum to 1, non-negative | — | `test_linear_basis_is_hat_functions` |
| Degree 1: value | `numpy.interp` | `test_linear_matches_np_interp` |
| Degree 1: value and first derivative | Newton form of $P_1$ on each interval (notes 10/01) | `test_linear_matches_newton_form` |
| Degree 1: derivative is a right-continuous step function; second derivative is zero | — | `test_linear_derivative_is_right_continuous_step` |
| Degree and end-slope arguments checked | — | `test_degree_arguments_checked` |

All benchmark comparisons agree to $10^{-12}$ or better. `tests/test_linalg.py` has 5 tests of the tridiagonal solver against `numpy.linalg.solve` (the $(-1, 2, -1)$ finite-difference matrix, a random non-symmetric system, a single equation, a zero pivot, mismatched lengths) and 5 tests of the dense LU with pivoting used by the bootstrap (Section 1.2 viii).

The test knots in `tests/test_interpolation.py` use 14 Treasury tenors with simple synthetic rates: these tests check mathematical properties, not the market curve. Curve-level tests on the 2026-11-23 SOFR data (repricing of every instrument, positive forwards, no jump at 3Y, sensitivity to each quote) are in `tests/test_bootstrap.py` (Section 1.2 viii).

---

## Part II. Hull-White Model and Calibration

Code: `src/hwoas/model/hull_white.py` (closed forms), `src/hwoas/model/calibration.py` (calibration), `src/hwoas/marketdata/vols.py` (VCUB data), `scripts/checks/mean_reversion.py` (stability of $a$ and effect on the OAS). For the alternatives in vi: `src/hwoas/model/gaussian.py` (time-dependent volatility, two factors), `src/hwoas/pricing/quadrature.py` (second pricing method), `scripts/checks/calibration_alternatives.py`.

#### i. Purpose

Turn the SOFR curve and the swaption market into a model of the short rate that can price the issuer's call. Two numbers are needed: the mean reversion $a$ and the volatility $\sigma$.

#### ii. Overview

1. **Model.** One-factor Hull-White with constant $a$ and $\sigma$. It fits the initial curve exactly.
2. **Step 1, $a$.** Least squares on the 12 VCUB swaptions closest to the bond (expiries 9M, 1Y, 2Y, 3Y; tenors 1Y, 2Y, 3Y), with a separate $\sigma$ for each expiry. Only $a$ is kept.
3. **Step 2, $\sigma$.** Least squares on the 8 co-terminal swaptions (expiry = call date, swap end = bond maturity), with $a$ fixed.

Result on 2026-11-23: $a$ = 0.0854 and $\sigma$ = 131.46 bp.

#### iii. Data

- Bloomberg VCUB, USD RFR BVOL cube, normal vol, ATM, mid, 11/23/26: `data/raw/bloomberg/vcub_usd_sofr_atm_normal_2026-11-23.csv`, typed in from the VCUB screenshot (kept locally, not in the repository; see `data/DATA_SOURCES.md`). The screen shows the date but no time.
- The 12 swaptions of step 1 are quoted cells, with no interpolation. The 8 of step 2 lie between cells and are interpolated.
- SOFR curve from Part I; call dates from the bond terms.

#### iv. Specification

**Model** (FixedIncome2025 notes, Ch. 21 and Appendix H). With $x_t = r_t - f(0,t)$ and $x_0 = 0$:

$$
\begin{aligned}
dx_t &= (y(t) - a x_t)\,dt + \sigma\,dW_t, & y(t) &= \sigma^2\,\frac{1 - e^{-2at}}{2a} \\
P(t,T \mid x) &= \frac{P(0,T)}{P(0,t)}\,e^{-G(t,T)\,x - \frac12 G(t,T)^2 y(t)}, & G(t,T) &= \frac{1 - e^{-a(T-t)}}{a}
\end{aligned}
$$

**Swaption price.** Jamshidian's decomposition: find $x^*$ at which the coupon bond is worth its strike (Newton), then add up options on zero-coupon bonds. For an ATM swaption with annuity $A$ and expiry $T$, the price is converted to a normal vol:

$$
\begin{aligned}
\sigma^{\text{model}} &= \frac{\text{Hull-White price}}{A\sqrt{T/(2\pi)}}
\end{aligned}
$$

**Step 1** (`calibrate_mean_reversion`). For expiry $e$ and tenor $n$:

$$
\begin{aligned}
(\hat a, \hat\sigma_{9M}, \hat\sigma_{1Y}, \hat\sigma_{2Y}, \hat\sigma_{3Y}) &= \arg\min \sum_{e,n} \left(\sigma^{\text{model}}_{e,n}(a, \sigma_e) - \sigma^{\text{mkt}}_{e,n}\right)^2
\end{aligned}
$$

**Step 2** (`calibrate_sigma`). $\hat\sigma = \arg\min_\sigma \sum_{k=1}^{8} \left(\sigma^{\text{model}}_k(\hat a, \sigma) - \sigma^{\text{mkt}}_k\right)^2$.

- Both use Gauss-Newton with central-difference derivatives: $J^\top J\,\Delta p = -J^\top r$, solved by the project LU. Step 1 halves the update while a parameter is not positive or the sum of squares rises. All swaptions have equal weight.
- `calibrate` runs both steps. Every script takes $a$ and $\sigma$ from it, so no script holds a fixed $a$.
- Swaption conventions: annual fixed leg, ACT/360, Modified Following. In step 2 the leg is rolled back from 9/28/2029, with a short first period.
- `atm_normal_vol` interpolates linearly in expiry and in tenor (bilinear) and is flat outside the grid. Tenors below 1Y take the 1Y column; this affects swaptions 6 to 8.

**Result of step 1** (`results/mean_reversion_fit.csv`): RMSE 0.43 bp in 6 iterations, largest error 0.74 bp. With $a$ = 0.03 and the same freedom in $\sigma$ the RMSE is 2.48 bp. Normal vol, bp:

| Expiry | Tenor | Market | $a$ = 0.0854 | $a$ = 0.03 |
|---|---|---|---|---|
| 9M | 1Y / 2Y / 3Y | 125.1 / 120.6 / 115.4 | 125.3 / 120.3 / 115.6 | 122.2 / 120.4 / 118.7 |
| 1Y | 1Y / 2Y / 3Y | 126.5 / 120.4 / 115.4 | 125.7 / 120.6 / 115.9 | 122.6 / 120.7 / 119.0 |
| 2Y | 1Y / 2Y / 3Y | 118.8 / 113.5 / 109.9 | 118.7 / 113.9 / 109.5 | 115.7 / 114.1 / 112.5 |
| 3Y | 1Y / 2Y / 3Y | 112.0 / 107.5 / 104.4 | 112.4 / 107.9 / 103.7 | 109.6 / 108.0 / 106.4 |

At a given expiry the market vol falls by 8 to 11 bp from the 1Y to the 3Y tenor. With $a$ = 0.03 the model falls by only 3 to 4 bp.

**Result of step 2** (`results/hw_calibration.csv`): RMSE 1.19 bp.

| Expiry | Market (bp) | Model (bp) | Error (bp) |
|---|---|---|---|
| 09/27 | 120.50 | 120.40 | −0.10 |
| 12/27 | 121.18 | 119.72 | −1.46 |
| 03/28 | 120.87 | 119.33 | −1.54 |
| 06/28 | 120.46 | 119.39 | −1.07 |
| 09/28 | 119.95 | 120.23 | 0.28 |
| 12/28 | 118.13 | 118.97 | 0.84 |
| 03/29 | 116.45 | 117.76 | 1.31 |
| 06/29 | 114.74 | 116.55 | 1.81 |

#### v. Rationale

- **One factor.** The call depends mainly on one thing: the level of rates to 9/28/2029 on each call date. Pietersz and Pelsser (2005, p. 21) find that single-factor and multi-factor models hedge Bermudan swaptions almost equally well. Counter-evidence: Gatarek and Jabłecki (2021, Section 4) find one-factor Hull-White prices above those of multi-factor models, by almost 15% for a 20-year non-call 10; for their 6-year and 11-year non-call 1 deals the models are close. This bond is a 3-year non-call 1. On this bond a two-factor model moves the OAS by −0.4 bp (vi); it gives the call slightly more value than one factor does, the opposite sign to Gatarek and Jabłecki.
- **Co-terminal swaptions for $\sigma$.** Exercising the call is like entering the swap that ends at the bond's maturity. Hull and White (2000, p. 11) calibrate a 5-year Bermudan to the 1×4, 2×3, 3×2 and 4×1 swaptions, and Pietersz and Pelsser (2005, p. 6) and Närhi (2026, p. 61) do the same. These sources price Bermudan swaptions; applying the set to a callable bond is this project's step. For agency bonds, taking the volatility from the swaption market is current practice according to Kalotay, Yang and Fabozzi (2007).
- **Co-terminal swaptions do not identify $a$.** With $a$ = 0.01, 0.03, 0.05 and 0.10 their RMSE is 1.12, 1.13, 1.14 and 1.22 bp. Russo and Torri (2019, pp. 15–16) describe the same problem: with one set of co-terminal swaptions the error surface is a long valley, and they advise adding swaptions.
- **Same expiry, different tenors for $a$.** At one expiry, any level or time dependence of $\sigma$ moves all tenors together, so the fall of the vol with tenor is due to $a$ alone. Domagała (2026, pp. 14–15) uses such a set for $a$. The separate $\sigma$ per expiry keeps the term structure of vol from leaking into $a$: with a single $\sigma$ for all 12 cells, $a$ is 0.0965 and the RMSE is 1.09 bp.
- **Which 12 cells is a judgment.** Their expiries and tenors enclose the call dates (0.85 to 2.6 years) and the remaining terms (up to 2 years). The estimate is stable inside this block (vi) and not outside it.
- **Constant $\sigma$ in step 2.** Eight quotes, one parameter: no overfitting, and the error (1.2 bp) is small against the rest of the uncertainty. Hull and White (2000, p. 17) warn that many time-dependent parameters make the model's future behaviour implausible. Most of the Bermudan literature uses a piecewise-constant $\sigma(t)$; see vi.
- **Gauss-Newton by the normal equations.** Each step is a linear regression, which the course solves this way (numerical analysis notes, 10/01). The parameters are few and well separated once $\sigma$ is free by expiry.
- **Normal vols as targets.** VCUB quotes them, and Trolle and Schwartz (2014, p. 2313) note that most market participants think in normal vols because they are more uniform across the grid.

#### vi. Alternatives

**Mean reversion** (`results/mean_reversion.csv`; $\sigma$ recalibrated to the co-terminal set in each row; OAS at the BVAL mid):

| Case | $a$ | RMSE of the fit (bp) | $\sigma$ (bp) | OAS (bp) |
|---|---|---|---|---|
| **12 near cells, one $\sigma$ per expiry (used)** | 0.0854 | 0.43 | 131.46 | **22.67** |
| The same, leaving out one expiry or one tenor (7 cases) | 0.080–0.090 | 0.29–0.48 | 130.5–132.3 | 22.60–22.74 |
| 12 near cells, a single $\sigma$ | 0.0965 | 1.09 | 133.45 | 22.51 |
| 9M–3Y × 1Y–5Y (20 cells) | 0.0731 | 1.12 | 129.25 | 22.84 |
| 1Y–10Y × 1Y–10Y (49 cells) | 0.0350 | 2.72 | 122.62 | 23.37 |
| Fixed at 0.03 (used until 2026-12-25) | 0.03 | 2.48 | 121.76 | 23.44 |

- **$a$ = 0.03 is the convention.** Ron (2000, p. 8) reports that Bloomberg fixed it at 0.03; Domagała (2026, p. 20) and Närhi (2026, p. 63) also fix it at 3%. It is close to the fit over the whole table, but it does not fit the part of the table that prices this bond. It is kept as a sensitivity.
- **The choice moves the OAS by less than 1 bp** (22.46 to 23.44 for $a$ from 0.10 to 0.03), against 6.4 bp for half the bid–ask range.

**Other choices**

| Alternative | Effect on the OAS | Status |
|---|---|---|
| Piecewise-constant $\sigma(t)$, exact fit to the 8 swaptions | −0.18 bp | Not used: 8 parameters for a 0.2 bp change |
| Two-factor Gaussian model, exact fit to the 8 swaptions | −0.43 bp (−0.25 bp against $\sigma(t)$) | Not used: small effect, and the correlation is not identified |
| Swaption expiry on the notice date instead of the call date | −0.11 bp (`results/notice_calibration.csv`) | Not used |
| Leave out swaptions 6 to 8 (tenor below 1Y) | −0.4 bp* | Not used |
| Vega weights; price errors instead of vol errors | −0.2; −0.3 bp* | Not used |
| Linear interpolation of total variance in expiry | +0.3 bp* | Not used |
| `scipy.optimize.least_squares` | — | Test benchmark only |

The first two rows come from `scripts/checks/calibration_alternatives.py` (below), the third from `scripts/checks/pde_checks.py`. Those marked * are one-off checks that are not in the repository, measured at $a$ = 0.03.

**Time-dependent volatility and a second factor** (`results/calibration_alternatives.csv`, `sigma_t.csv`; BVAL mid):

| Model | RMSE, 8 co-terminal (bp) | RMSE, 12 near cells (bp) | OAS (bp) | Change (bp) |
|---|---|---|---|---|
| One factor, constant $\sigma$ (used) | 1.19 | 1.44 | 22.69 | — |
| One factor, $\sigma(t)$ from 123 to 138 bp | 0 | 0.57 | 22.51 | −0.18 |
| Two factors, $\rho$ = −0.67 (fitted) | 0 | 0.69 | 22.26 | −0.43 |
| Two factors, $\rho$ fixed at −0.9 / −0.3 / 0 | 0 | 0.61 / 0.78 / 0.81 | 22.34 / 22.20 / 22.16 | −0.35 / −0.49 / −0.53 |

- **Two-factor model.** $r_t = f(0,t) + x_1 + x_2$ with $dW_1 dW_2 = \rho\,dt$. Four parameters ($a_2, \sigma_1, \sigma_2, \rho$) are fitted to 20 VCUB swaptions (9M–3Y × 1Y, 2Y, 3Y, 5Y, 10Y); $a_1$ is set to 0.001 because the unconstrained fit drives it to zero. Both volatilities are then scaled by one piecewise-constant $c(t)$, so that the 8 co-terminal swaptions are matched exactly. The comparison with $\sigma(t)$ is therefore between models that agree on those 8 prices.
- **$\rho$ is not identified by ATM swaptions.** The RMSE on the 20 cells is 1.25 bp at the best fit and 1.26 to 1.28 bp for $\rho$ from −0.9 to 0. The OAS moves by 0.2 bp over that range, so the conclusion does not depend on it.
- **Second pricing method.** The PDE has one factor and one constant $\sigma$. These cases use backward induction over the 8 notice dates instead: the conditional expectation is a sum over a grid with the exact Gaussian transition density (trapezoidal rule). The FixedIncome2025 notes use the trapezoidal rule to derive Crank–Nicolson (18.1). No interpolation and no time steps between notice dates are needed. The production model stays on the PDE.
- **By-product: an independent check of the PDE.** For the production model the quadrature gives 22.6886 bp and the PDE, extrapolated to zero grid size, 22.6886 bp (`results/quadrature_check.csv`). The 0.02 bp between 22.69 here and 22.67 elsewhere is the PDE grid error already in the error budget.

#### vii. Assumptions and Limitations

- **Volatility at the strike is missing.** The call strike is 5%, 50 to 66 bp above the forward swap rates, but the calibration uses ATM vols. Hull-White cannot be fitted to a smile (notes 21.41): with one $\sigma$ its normal vol at 5% differs from ATM by only 0.1 to 0.3 bp.
  - *Size.* A 1 bp change in all vols moves the OAS by 0.50 bp: 25.16 at −5 bp, 20.17 at +5 bp (`results/vol_level.csv`).
  - *Evidence from other dates.* Adachi et al. (2026, Figures 4, 12 and 16) plot USD SOFR smiles for three days in 2024–2025. Read off the figures and converted to normal vol, the vol 50 bp above ATM differs from ATM by −2.4 to +0.2 bp (1Y×2Y) and +2.5 to +3.1 bp (3Y×2Y). Trolle and Schwartz (2014, Table 2) report the skewness of USD swap rates for 2001–2010. Converted with a skew-normal distribution, it implies +1.9 to +3.2 bp on average at 50 to 66 bp above ATM (1Y×2Y and 2Y×2Y), and −1.6 to +8.1 bp within one standard deviation.
  - *Implication.* That range is worth about +0.8 to −4 bp of OAS, less than half the bid–ask range. It shows the order of magnitude only. It is not the smile of 2026-11-23 and is not used in any price. The off-ATM VCUB pages of that date are still to be collected.
- **$a$ is local.** It describes 9M–3Y expiries and 1Y–3Y tenors. A 30-year MBS needs its own estimate; the table gives 0.035 for 1Y–10Y × 1Y–10Y.
- **$a$ is high for the literature.** Pietersz and Pelsser (2005, p. 21) call 10% usually a high level; Russo and Torri (2019, p. 14) estimate 0.022 to 0.141 on EUR data for 2011–2016. Närhi (2026, p. 52, citing Andersen and Piterbarg) notes that calibrating $a$ often makes pricing unstable, so it is commonly left as a user input. Only one date is available here, so stability over time is not tested.
- **Constant $\sigma$ and one factor**: the errors show a pattern, negative for swaptions 1 to 4 and positive for 5 to 8. Removing it with $\sigma(t)$ lowers the OAS by 0.2 bp, and a second factor by another 0.3 bp (vi). Both were tested on one date and one bond; a longer non-call structure or an MBS may react more.
- **Terms differ slightly**: the bond pays semiannual 30/360 coupons, the swaptions annual ACT/360; the swaptions expire on the call date, not on the notice date.
- **Bilinear interpolation** is used in practice (Närhi, 2026, p. 55; Pietersz and Pelsser, 2005, p. 11) but is not in the numerical analysis notes, which cover one dimension only. The flat vol for tenors below 1Y is an assumption.
- **Timing.** The curve quotes are later than 15:00 on 11/23, while the bond prices appear to be from 16:00 (Part III, "OAS definition, benchmark and spread decomposition", vii). VCUB carries no time; Bloomberg's OAS1 page, stamped 3 PM, shows 120.7 for 1Y×2Y against 120.35 on VCUB.

#### viii. Testing

`tests/test_hull_white.py`:

| Test | Result | Test name |
|---|---|---|
| Model reproduces the initial curve | To $10^{-14}$ relative | `test_bond_reconstruction_fits_curve` |
| Zero-coupon option put–call parity; ATM payer = receiver | To $10^{-14}$; $10^{-10}$ relative | `test_zcb_option_put_call_parity`, `test_atm_payer_equals_receiver` |
| Jamshidian price vs numerical integration under the forward measure (`scipy.integrate.quad`) | To $10^{-7}$ relative | `test_jamshidian_matches_numerical_integration` |
| VCUB interpolation returns the quoted cells; the 12 swaptions carry the quoted vols | Exact | `test_vcub_interpolation_hits_grid`, `test_vcub_swaptions_read_the_quoted_cells` |
| **V2:** known $a$ (0.02, 0.0854, 0.15) and four $\sigma$'s recovered from model vols | To $10^{-6}$ relative | `test_mean_reversion_recovered_from_model_vols` |
| **V2:** known $\sigma$ recovered from model vols | To $10^{-9}$ relative | `test_sigma_recovered_from_model_vols` |
| $a$ and RMSE vs `scipy.optimize.least_squares` on market vols, from starting values 0.01 and 0.2 | $a$ to $10^{-5}$ relative | `test_mean_reversion_matches_scipy_least_squares` |
| One tenor per expiry is rejected ($a$ not identified) | Raises | `test_mean_reversion_needs_two_tenors` |
| Production values: $a$ = 0.0854, RMSE below 0.5 bp and 1.3 bp | Holds | `test_production_calibration` |
| Stored results: $a$ stays in 0.079–0.092 when one expiry or tenor is left out | Holds | `test_stored_mean_reversion_results` |

`tests/test_gaussian.py` (alternatives in vi):

| Test | Result | Test name |
|---|---|---|
| One factor with constant $\sigma$ equals the production closed forms | To $10^{-10}$ relative | `test_one_factor_equals_hull_white` |
| Two-factor swaption vs `scipy.integrate.dblquad`; put–call parity | To $10^{-4}$ relative; $10^{-12}$ | `test_two_factor_swaption_matches_dblquad`, `test_two_factor_swaption_put_call_parity` |
| Two factors with equal mean reversion reduce to one factor: swaption vols; OAS | To $10^{-6}$ relative; 0.002 bp | `test_degenerate_two_factor_swaptions`, `test_degenerate_two_factor_oas` |
| Two-factor fit vs `scipy.optimize.least_squares` | RMSE to $10^{-7}$ relative | `test_two_factor_fit_matches_scipy` |
| $\sigma(t)$ and $c(t)$ match the 8 co-terminal vols | To $10^{-6}$ bp | `test_scale_calibration_is_exact` |
| Variance accumulates correctly across a change of volatility | To $10^{-12}$ relative | `test_piecewise_scale_is_consistent` |
| Quadrature without the call equals the discounted cash flows | To $10^{-6}$ per 100 | `test_quadrature_bullet_is_exact` |
| **V3:** production OAS by quadrature vs PDE extrapolated from $m$ = 200 and 400 | To 0.001 bp | `test_quadrature_matches_pde` |
| Stored results: the alternatives match the 8 vols and change the OAS by 0 to −0.6 bp | Holds | `test_stored_calibration_alternatives` |

## Part III. Callable Bond Pricing

### Crank-Nicolson PDE solver

#### i. Purpose

Compute the value today of a claim that depends on the short rate and may be ended early by the issuer. It gives the price of the callable bond for a given spread; the OAS section below inverts that price.

#### ii. Overview

The Hull-White pricing PDE is solved backward from maturity on a grid in $x = r - f(0,t)$. Cash flows are added on their dates, and the call condition is applied on each notice date. Time stepping is Crank-Nicolson. The kink of the call condition is cell-averaged, which keeps the convergence regular, and is followed by two implicit-Euler half steps as a safeguard against oscillations. The forward rate enters as its exact average over each step, because it jumps on FOMC days.

#### iii. Data

No data of its own. It takes the curve (Part I), $a$ and $\sigma$ (Part II) and the bond terms (`fhlb_deep_dive_terms_2026-11-23.csv`).

#### iv. Specification

$$
\begin{aligned}
V_t + (y(t) - a x)\,V_x + \tfrac12 \sigma^2 V_{xx} - (x + f(0,t) + s)\,V &= 0
\end{aligned}
$$

with $s$ the OAS. With $L_h$ the central-difference operator, a step from $t_{n+1}$ back to $t_n$ solves

$$
\begin{aligned}
\left(I - \theta\,\Delta t\,L_h\right) V^{n} &= \left(I + (1-\theta)\,\Delta t\,L_h\right) V^{n+1}, & \theta &= \tfrac12
\end{aligned}
$$

| Item | Choice |
|---|---|
| Space grid | Uniform on $[-L, L]$, $L = 6\sqrt{y(T)}$ (6 standard deviations of $x$ at maturity), $m$ = 400 intervals, $x = 0$ a node |
| Time grid | A node on every cash-flow and notice date; equal steps of at most 1 day in between |
| Edges | $V_{xx} = 0$, substituted into the first and last interior rows |
| $f(0,t)$ | Average over the step, $(\ln P(0,t_n) - \ln P(0,t_{n+1}))/\Delta t$; $y(t)$ at the midpoint |
| Kink of the call condition | Cell averaging with 16 sub-points; the next step is replaced by two implicit-Euler steps of $\Delta t/2$ |
| Linear system | Tridiagonal, `scipy.linalg.solve_banded` (LAPACK `gtsv`) |

- `pde.solve(model, events, spread, grid)`; the bond is described by `callable_bond.bond_events`.
- `edges` replaces $V_{xx} = 0$ by given edge values. Only the checks use it.
- `Grid` also switches single features off for the convergence study: `theta`, `exact_forward`, `smooth`, `rannacher`. The defaults are the production settings.
- `observe` is called before each event and after each time step. The value surface and the call boundary are read from it.

#### v. Rationale

- **Why a PDE.** Not because it is the most accurate or the fastest method for this bond: with one Gaussian factor and 8 decision dates, quadrature is both (vi). It is kept because it is the method taught in the course and because it needs neither a transition density nor a small number of decision dates. d'Halluin et al. (2001, pp. 51, 71) prefer the PDE to a Green's function integral for the same reason: it still works when the parameters depend on time and no closed form exists. The critical rate is not a reason either, since quadrature gives it too.
- **Crank-Nicolson.** Second order in time for the cost of one tridiagonal solve per step (FixedIncome2025 notes, 18.1, derived from the trapezoidal rule; numerical analysis notes, Lecture 10 and 09/17).
- **Cell averaging makes the convergence regular.** The critical rate falls anywhere inside a grid cell, and its position changes from grid to grid. With averaging the error ratio stays between 3.9 and 4.1; without it the ratio jumps between 0.7 and 107 (viii). The price of this is a larger error on the production grid, 0.021 bp against 0.002 bp. It is accepted because a regular error can be estimated and extrapolated and an irregular one cannot.
- **Rannacher steps are a safeguard here, not a necessity.** Crank-Nicolson does not damp the high-frequency error created by rough data. Rannacher (1984, pp. 311–312) replaces the first steps by implicit Euler and shows that second order returns; for Crank-Nicolson he uses steps of $\Delta t/2$ (p. 312), as here. On this bond they change the OAS by 0.0003 bp. They cost almost nothing and are kept because Crank-Nicolson alone can make delta and gamma oscillate (Pooley, Vetzal and Forsyth, 2003, author's version, p. 8).
- **Difference from the literature.** Pooley et al. (2003, author's version, pp. 8–9) need both repairs for a digital option, whose payoff jumps. The call condition only has a kink: the value is continuous and its slope jumps (d'Halluin et al., 2001, p. 53). That is milder, and averaging alone is enough. Neither repair is in the course notes.
- **Average of $f(0,t)$ is this project's choice.** Rannacher (1984, p. 310) places the time nodes on the jump dates. Here $f$ multiplies $V$ and does not depend on $x$, so it contributes only the factor $e^{-\int f\,dt}$. A jump in $f$ therefore leaves $V$ continuous and as smooth in $x$ as before, and the exact average is enough. Adding a node on each of the 10 jumps changes the OAS by −0.0006 bp at 4-day steps and by nothing at 1-day steps, which already fall on those days (`results/pde_jump_nodes.csv`).
- **$V_{xx} = 0$ at the edges.** For a mean-reverting Gaussian rate no boundary condition is needed as $|r| \to \infty$, because information flows outward there (d'Halluin et al., 2001, p. 59). On a finite grid some closure is still required. $V_{xx} = 0$ is common in practice; Windcliff, Forsyth and Vetzal (2004, author's version, pp. 1, 18) prove a necessary condition for its stability in the Black-Scholes case and support sufficiency by experiments only. It is not in the course notes, which use Dirichlet and Neumann conditions.
- **SciPy for the linear system.** The solve is a general tool, not part of the model, and it took about two thirds of the pricing time when it was a Python loop. The library routine cuts one OAS from about 4 to 1.4 seconds and changes it by less than $10^{-11}$ bp. Google's tf-quant-finance also leaves this step to its library (`tf.linalg.tridiagonal_solve`). The project's own LU gives the same price and is kept as a test.
- **The system is well behaved.** Mean reversion points inward at both edges and $|y - ax|\,\Delta x / \sigma^2$ is at most 0.036, so the matrix is strictly diagonally dominant. LU without pivoting is therefore also safe; `gtsv` pivots in any case.

#### vi. Alternatives

**Edge condition** (`results/pde_boundary.csv`; OAS in bp, production step sizes):

| Edges at (standard deviations) | $V_{xx} = 0$ | Closed-form values |
|---|---|---|
| 1.5 | 22.6753 | 22.7298 |
| 2 | 22.6602 | 22.6689 |
| 3 | 22.6670 | 22.6672 |
| 4.5 | 22.667186 | 22.667186 |
| **6 (used)** | 22.667186 | 22.667186 |

**Method** (`results/pde_method_comparison.csv`; error against the extrapolated 22.6886 bp; time of one OAS on one machine):

| Method | OAS (bp) | Error (bp) | Seconds |
|---|---|---|---|
| PDE, $m$ = 200 | 22.6030 | −0.086 | 0.7 |
| **PDE, $m$ = 400 (used)** | 22.6672 | −0.021 | 1.4 |
| PDE, $m$ = 800 | 22.6832 | −0.005 | 3.1 |
| Quadrature, 201 nodes | 22.6881 | −0.0005 | 0.03 |
| Quadrature, 401 nodes | 22.6893 | +0.0007 | 0.03 |

| Alternative | Status |
|---|---|
| Quadrature over the notice dates | Used as the independent check, not for production: it needs the Gaussian transition density |
| Tree | Not implemented. Vachon and MacKay (2024) list trees, PDEs and Monte Carlo as the three classical methods; Bliss and Ronn (1998, p. 243) price callable Treasuries on a binomial lattice |
| Monte Carlo | Left for Part IV, where path dependence needs it. For early exercise it is usually less efficient (Vachon and MacKay, 2024). A one-off run (8 million paths, not in the repository) agrees with the extrapolated PDE to 0.01 bp |
| Implicit Euler throughout | First order; used in the ablation only |

Counter-evidence: d'Halluin et al. (2001, p. 66) need fewer nodes for the PDE (330) than for their Green's function integral (1000). They use other models, a 20-year bond and another integration rule.

#### vii. Assumptions and Limitations

- One factor and constant $\sigma$ (Part II). The quadrature check covers $\sigma(t)$ and two factors.
- The PDE and the quadrature share the curve, the parameters, the bond terms and the zero-coupon bond formula. Their agreement shows that the numerical solution is right, not that the model is.
- d'Halluin et al. (2001, pp. 65–66) saw no gain from smoothing the data and attribute this to a very small first step after the call date. Here the steps are equal, and cell averaging does help.
- The time stepping literature read here is from 1984 to 2004. No recent paper in a leading journal was found that tests Crank-Nicolson with Rannacher steps.
- The 2027-03-28 coupon falls on a Sunday and is not moved; paying it on Monday would change the OAS by about 0.02 bp (one-off check).

#### viii. Testing

Ratio of successive errors (option on the coupon bond, against Jamshidian) and of successive price changes (callable bond) when $\Delta x$ and $\Delta t$ are halved, $m$ = 50 to 1600 (`results/pde_convergence_ablation.csv`); 4 means second order:

| Variant | Option | Callable bond |
|---|---|---|
| Crank-Nicolson, no repair | 0.8–15 | 0.8–18 |
| Smoothing only (cell averaging and Rannacher steps) | 0.7–7.5 | 0.5–34 |
| Exact average of $f$ only | 1.8–33 | 1.6–14 |
| **Both (used)** | 3.9–4.1 | 4.0 |
| Implicit Euler with both | 0.3–1.9 | 1.0–1.8 |

The two parts of the smoothing, switched separately with the exact average of $f$ on, $m$ = 50 to 800 (`results/pde_kink_repairs.csv`):

| Cell averaging | Rannacher steps | Error ratio, option | Ratio of price changes, callable bond | Production OAS (bp) |
|---|---|---|---|---|
| No | No | 3.5–33 | 1.1–13 | 22.6909 |
| No | Yes | 0.7–107 | 2.2–6.4 | 22.6912 |
| Yes | No | 3.9–4.0 | 3.9–4.0 | 22.6669 |
| **Yes** | **Yes (used)** | 3.9–4.0 | 3.9–4.1 | 22.6672 |

| Test | Result | Test name |
|---|---|---|
| **V2:** zero-coupon bond; bond without the call vs discounted cash flows | To $10^{-8}$; $10^{-6}$ | `test_zero_coupon_bond_matches_curve`, `test_bullet_bond_matches_discounted_cash_flows` |
| **V2:** European option on the coupon bond, call and put, vs Jamshidian | To $10^{-4}$ per 100 | `test_european_coupon_bond_option_matches_jamshidian` |
| **V2:** one call date vs bond minus option | To $10^{-4}$ per 100 | `test_one_call_date_equals_bullet_minus_call_option` |
| Observed order of convergence | Above 1.7 | `test_second_order_convergence` |
| Same price with the project's tridiagonal LU | $10^{-10}$ per 100 | `test_price_matches_the_project_tridiagonal_solver` |
| Implicit Euler ($\theta = 1$) is first order on a zero-coupon bond | Error ratio 2.0 ± 0.1 | `test_implicit_euler_is_first_order` |
| The observer sees every step and event and does not change the price | Exact | `test_observer_sees_every_step_and_event` |
| **V3:** production OAS vs quadrature | To 0.001 bp after extrapolation | `test_quadrature_matches_pde` |
| Exact edge values at 1.5 standard deviations give the discounted cash flows | To $10^{-5}$ per 100 | `test_closed_form_edges_price_the_bullet` |
| Closed-form edges vs $V_{xx} = 0$ at 6 standard deviations | To $10^{-9}$ per 100 | `test_edge_condition_does_not_matter_at_six_standard_deviations` |
| Jumps of $f(0,t)$ before maturity | 10 found | `test_jump_times_are_the_fomc_days_and_two_swap_knots` |
| Stored results of `scripts/checks/pde_checks.py` | Holds | `test_stored_pde_checks` |

Grid error of the OAS at the production grid: 0.021 bp; moving the edges from 6 to 9 standard deviations: below $10^{-9}$ bp (`results/oas_error_budget.csv`).

### Call decision and notice period

#### i. Purpose

Value the issuer's call on the date the decision is actually made. The bond terms require at least 5 business days' notice, so the issuer decides before the call date, not on it.

#### ii. Overview

For a call date $t_c$ the PDE applies the call condition on the notice date $t_n$, 5 business days earlier. The issuer compares the value of leaving the bond outstanding with the value of a called bond, which is a certain payment at $t_c$. Between $t_n$ and $t_c$ nothing is left to decide.

#### iii. Data

`call_notice_business_days` = 5 for all four bonds, from the Bloomberg DES Schedules pages (screenshots 29, 32, 41, 44: "minimum 5 business days notice"). Business days follow the Federal Reserve calendar in `hwoas.dates`.

#### iv. Specification

- `CallableBond.notice_days`; `CallableBond.notice_date(t_c)` moves that many business days back from the unadjusted call date.
- `pricing.pde.issuer_call_notice` applies, at $t_n$,

$$
\begin{aligned}
V(t_n^-, x) &= \min\left(V(t_n^+, x),\; K\,P(t_n, t_c \mid x)\,e^{-s(t_c - t_n)}\right)
\end{aligned}
$$

- $K$ is everything a called bond pays at $t_c$: 100 plus the coupon on a coupon date, or plus accrued interest otherwise. $V(t_n^+, x)$ already contains the coupon paid at $t_c$. $P(t_n,t_c\mid x)$ is the Hull-White closed form and $s$ is the OAS.
- `notice_days = 0` applies $V = \text{coupon} + \min(V, K')$ on the call date itself ($K'$ excludes the coupon), the rule used at tag `v1.0-callable-bond`.
- The condition has a kink, so cell averaging and the Rannacher steps apply on the notice date.
- `results/call_boundary.csv` gives the critical short rate on each notice date, with the OAS (`r_star_pct`) and without it (`r_star_ex_oas_pct`).

Results (BVAL mid, $a$ = 0.0854, $\sigma$ = 131.46 bp):

| | Decision on the call date | 5 business days' notice |
|---|---|---|
| OAS (bp) | 22.16 | 22.67 |
| Option cost (bp) | 47.11 | 46.60 |
| Option value (per 100) | 1.269 | 1.255 |
| Effective duration (years) | 1.660 | 1.662 |
| Effective convexity | −50.6 | −51.1 |
| First critical short rate, without OAS | 4.11% on 9/28/2027 | 4.10% on 9/21/2027 |

#### v. Rationale

- **Follows the contract.** With notice, the issuer decides on less information, so the option is worth less and the OAS is higher at the same price.
- **The issuer calls when it pays to.** The FHLBanks' combined financial report for 2024 (p. 75; the 2025 report repeats it on p. 67) says that a hedged callable bond is typically called when the call feature of the swap is exercised, and an unhedged one when it can be replaced at a lower cost. Kalotay, Yang and Fabozzi (2007) report that refunding efficiency (savings divided by the option value given up) is widely used for agency calls, and that sophisticated issuers are reluctant to call below 100%, which is the optimal rule. For the Treasury, Bliss and Ronn (1998, pp. 235–237, 243) find the call record reasonably optimal on balance.
- **Minimum notice is the right date.** The terms allow earlier notice, but waiting until the last permitted date never costs the issuer anything, because it only adds information.
- **Established method.** d'Halluin, Forsyth, Vetzal and Labahn (2001, p. 53) also take the smaller of the two values on the notice date, with the call price plus coupon discounted from the call date. They obtain the discount factor from the PDE; here the Hull-White closed form gives it directly, with no extra solve.
- **Discounting includes the spread.** Both sides of the comparison are obligations of the same issuer, so both are discounted at the short rate plus $s$.

#### vi. Alternatives

| Alternative | Status |
|---|---|
| Decide on the call date (ignore notice) | Used until 2026-12-25; OAS 0.50 bp lower. Still available with `notice_days = 0` |
| Discount factor over the notice period from a second PDE solve | Not needed: closed form available in Hull-White |
| 10 business days' notice | Sensitivity only: OAS 23.18 bp |
| Swaptions that expire on the notice date in the calibration | Not used: OAS −0.11 bp with the swap still starting on the call date, −0.02 bp with both moved (`results/notice_calibration.csv`) |

**Other call rules** (`results/call_behaviour.csv`; OAS in bp at the BVAL mid):

| Rule | 5 09/28/29 | 4½ 08/27/29 | 5.22 08/29/29 | 5 06/29/29 |
|---|---|---|---|---|
| **Optimal (used)** | 22.67 | 37.10 | 27.44 | 29.51 |
| Follows a cancellable swap, floating spread 0 / 20 / 50 bp | 23.56 / 22.68 / 23.69 | 39.23 / 37.54 / 37.28 | 28.79 / 27.55 / 28.17 | 30.96 / 29.67 / 30.05 |
| Pays 0.10 / 0.25 / 0.375 per 100 to refinance | 22.75 / 23.11 / 23.60 | 37.19 / 37.58 / 38.07 | 27.53 / 27.92 / 28.42 | 29.61 / 30.06 / 30.64 |
| Calls with probability 90% / 75% / 50% when it should | 23.66 / 25.63 / 31.21 | 37.62 / 38.67 / 41.66 | 28.64 / 31.01 / 37.64 | 30.49 / 32.42 / 37.82 |

- **The OAS is a lower bound with respect to issuer behaviour.** The optimal rule gives the lowest bond value at any spread, so every other rule needs a higher OAS to match the same price. Kalotay, Williams and Fabozzi (1993, p. 46) make the first point: any other set of exercise decisions can only raise the value of the bond to the investor.
- The first bond keeps the lowest OAS in every row.
- The cancellable-swap rule is this project's own model of the statement in the financial report. The floating spread of the actual swap, and whether this bond is swapped at all, are not known. The 0.375 is the transaction cost in the agency example of Kalotay et al. (2007).
- The refinancing-cost rule raises the call price in the issuer's decision, as Kalotay, Williams and Fabozzi (1993, p. 43) suggest. They add (p. 44) that debt is usually refinanced at maturity too, and that leaving out that cost works against calls close to maturity. The rule here leaves it out.

#### vii. Assumptions and Limitations

- The issuer always gives notice on the last permitted date and calls whenever that is cheaper on the model. Refinancing costs and slower calls enter only as the sensitivities in vi; partial calls are not modelled.
- **No data on how promptly agencies call.** No study of it was found, and the FHLBanks' call history has not been collected. Evidence against prompt calls exists for other issuers: Bliss and Ronn (1998, p. 237) count 11 Treasury bonds with suboptimal decisions in 1932–1971, and Chen, Cohen and Liu (2022, working paper, p. 10) report that over 70% of the municipal bonds callable in 2018 were not called within a year.
- Calls can also come too early: Kalotay et al. (2007) show that the usual efficiency formula overstates efficiency when the new bond is callable, which leads to premature calls.
- Call payments are placed on the unadjusted call date, also when it is not a business day.
- Each co-terminal swaption still expires on the call date, not on the notice date.

#### viii. Testing

| Test | Result | Test name |
|---|---|---|
| One call date with notice vs closed form (Jamshidian split into zero-coupon exchange options) | $1.4 \times 10^{-5}$ per 100 on the production grid; error ratio above 3 per grid halving | `test_one_call_date_with_notice_matches_closed_form` |
| Notice dates of the 8 calls (12/20/2028 skips Christmas) | Exact | `test_notice_dates`, `test_subtract_business_days` |
| `notice_days = 0` on the futures curve gives the v1.0 OAS, 23.2374 bp | To $2 \times 10^{-3}$ bp | `test_zero_notice_reproduces_v1_oas` |
| OAS rises with notice of 0, 5 and 10 business days | Holds | `test_oas_rises_with_notice` |
| Critical rates vs `results/call_boundary.csv` | To $10^{-4}$ | `test_critical_rates_match_the_stored_boundary` |
| Every other call rule gives a higher OAS; probability 100% gives the optimal rule | Holds; $10^{-8}$ bp | `test_optimal_rule_gives_the_lowest_oas` |
| Forward-starting swaption vol: spot-start case vs Jamshidian; 7-day lag vs `scipy.integrate.quad` | To $10^{-5}$; $2 \times 10^{-6}$ relative | `test_forward_start_vol_reduces_to_the_spot_start_formula`, `test_forward_start_vol_matches_scipy_quad` |

### OAS definition, benchmark and spread decomposition

#### i. Purpose

State exactly what the OAS of 22.67 bp means: which rate the spread is added to, how it is compounded, what it is measured against, how it splits the Z-spread, and how far the number can be trusted.

#### ii. Overview

The OAS is the constant $s$ added to the SOFR short rate on every path that makes the model price equal the market dirty price. The Z-spread is the same spread for the cash flows to maturity, with no call and no volatility. Their difference is the option cost. `scripts/checks/oas_checks.py` tests the choices behind these numbers on all four FHLB bonds.

#### iii. Data

- Prices, bond terms, SOFR curve and swaption volatilities as in Parts I to III.
- Treasury par yields of 11/23/2026 (`data/raw/treasury`), for the Treasury benchmark only.
- S490 rates on Bloomberg's OAS1 page, stamped "11/23 3PM" (`data/raw/bloomberg/oas1_s490_3pm_2026-11-23.csv`, two decimals), for the timing check only.

#### iv. Specification

$$
\begin{aligned}
P_{\text{mkt}} &= \frac{1}{P(0,t_{\text{settle}})}\; \min_{\tau}\; \mathbb{E}^{Q}\Big[\sum_i CF_i(\tau)\, e^{-\int_0^{t_i} (r_u + s)\,du}\Big] && \text{OAS } s \\
P_{\text{mkt}} &= \frac{1}{P(0,t_{\text{settle}})}\; \sum_i CF_i\, P(0,t_i)\, e^{-z\,t_i} && \text{Z-spread } z \\
\text{option cost} &= z - s
\end{aligned}
$$

- $\tau$ is the issuer's call rule, decided on the notice dates; $CF_i(\tau)$ are the cash flows it leaves.
- $s$ and $z$ are continuously compounded, ACT/365, and run from the trade date.
- $s$ enters both sides of the call comparison (see "Call decision and notice period").
- `solve_oas`: PDE and Brent. `solve_z_spread`: discounted cash flows and Brent, with no model.
- Semiannual equivalent, with $z_T$ the continuous zero rate at maturity: $2\,(e^{(z_T+s)/2} - e^{z_T/2})$.

Results (bp, BVAL mid; `results/oas_definition.csv`):

| | 5 09/28/29 | 4½ 08/27/29 | 5.22 08/29/29 | 5 06/29/29 |
|---|---|---|---|---|
| OAS, continuous (used) | 22.67 | 37.10 | 27.44 | 29.51 |
| OAS, semiannual | 23.19 | 37.98 | 28.08 | 30.20 |
| Z-spread, continuous | 69.27 | 63.73 | 79.78 | 71.07 |
| Z-spread, semiannual | 70.96 | 65.28 | 81.75 | 72.81 |
| Option cost | 46.60 | 26.63 | 52.34 | 41.56 |
| Option value (per 100) | 1.255 | 0.690 | 1.373 | 1.026 |

#### v. Rationale

- **Spread on the short rate.** Boyarchenko, Fuster and Lucca (2015, p. 6, eq. 2.1) define the OAS as the constant spread to baseline rates that equates model and market prices, added to each period's short rate. Babbel and Zenios (1992, p. 65) use the same equation. Kalotay, Williams and Fabozzi (1993, p. 45) give the definition for callable bonds, measured over the issuer's own curve instead of SOFR.
- **Option cost = Z-spread − OAS.** The same paper (2015, p. 6, footnote 9) calls the difference between the zero-volatility spread and the OAS a measure of the value of the embedded option. It ties to the option value: the average price sensitivity to the spread, 0.0269 per 100 per bp, times 46.60 bp is 1.255, equal to the option value (all four bonds agree to $10^{-3}$).
- **Continuous compounding.** It is the natural unit when the spread is added to a short rate. QuantLib solves in the same unit and converts afterwards, at the zero rate of the maturity (`callablebond.cpp`, `continuousToConv`); the semiannual row uses that conversion.
- **Spread inside the call comparison.** QuantLib does the same: the spread is set on the short-rate tree, so the value compared with the call price already contains it, and the adjustment of the call price for a nearby coupon date uses a discount factor that includes the spread (`treecallablebondengine.cpp`, `discretizedcallablefixedratebond.cpp`). Kalotay, Williams and Fabozzi (1993) imply the same: the OAS is added to every forward rate on the tree (p. 45), and the call price is compared with values computed on that tree (p. 42). They do not discuss the choice, and no paper that argues for it was found. Leaving the spread out raises the OAS by 0.90 bp (`results/call_behaviour.csv`, swap rule at 0 bp).
- **SOFR as the benchmark.** The volatilities come from SOFR swaptions and the hedges are swaps. Boyarchenko, Fuster and Lucca (2018, p. 13) measure OAS against swaps rather than Treasuries for the same two reasons.
- **Z-spread without the model.** It depends only on the curve and the cash flows. The PDE gives the same number to $2 \times 10^{-5}$ bp in 1.1 seconds instead of 0.001; it is kept as a test.

#### vi. Alternatives

**Treasury benchmark** (`results/oas_benchmark.csv`). Bloomberg's fixed income indices measure OAS against the Treasury curve (index methodology, p. 55), and BVAL prices callable agencies with an OAS model based on the issuer's bullet curve (BVAL methodology, Section 3.2), so an OAS from either is not comparable with this one. There are no Treasury option volatilities in the project, so two cases are shown.

| OAS (bp) | 5 09/28/29 | 4½ 08/27/29 | 5.22 08/29/29 | 5 06/29/29 |
|---|---|---|---|---|
| SOFR (used) | 22.67 | 37.10 | 27.44 | 29.51 |
| Treasury, $a$ and $\sigma$ unchanged | 12.33 | 25.35 | 18.19 | 20.46 |
| Treasury, recalibrated to the same normal vols | 12.45 | 25.45 | 18.31 | 20.57 |

The level falls by about 10 bp because Treasury zero rates near 2.85 years are 16 bp above SOFR; the order of the four bonds is unchanged.

| Alternative | Status |
|---|---|
| Spread accrues from the settlement date | Not used: OAS +0.04 bp, Z-spread +0.07 bp |
| Semiannual quotation | Reported above, not used in calculations |
| Multiplicative spread on the short rate | Not used. Babbel and Zenios (1992, p. 68) propose it because a constant spread distorts a lognormal model; Hull-White rates are normal, and a constant only shifts them |

#### vii. Assumptions and Limitations

**The inputs are not from one moment.** This is the largest known problem with the inputs.

- *Bond.* The HP page is headed "At 16:00, Source BVAL", and the prices in that header are those of its latest row, 11/25. The 11/23 row is therefore read as a 16:00 price; that is an inference. BVAL has 15:00 and 16:00 snapshots in New York (BVAL methodology, p. 3), and Bloomberg's indices generally price U.S. bonds at 16:00 (index methodology, p. 53).
- *Curve.* The ICVS quotes carry no time. The same curve on OAS1, stamped 3PM, is 0 to 1 bp lower up to 6M, 2.4 bp at 1Y, 3.2 to 3.8 bp from 2Y to 10Y and 0.8 bp at 30Y (`results/curve_timing.csv`). A gap that changes this much with tenor is not a quoting convention.
- *Independent evidence.* SR3 settlements, taken in the minute before 15:00, imply a 1Y rate of 4.527%, against 4.53% on OAS1. The HP bids imply 4.552%, against 4.554% on ICVS. The curve used here is therefore later than 15:00. How much later is not known.
- *Effect* (`results/oas_timing.csv`). On the 3PM curve the OAS is 25.72 bp, 3.05 bp higher; halfway between the two curves it is 24.19 bp. The four bonds move together (+3.0 to +3.3 bp) and keep their order. The production curve is not changed, because a 16:00 curve is not available.

**How far to trust 22.67 bp** (`results/oas_uncertainty.csv`). The sources are not independent random errors, so they are not added in quadrature. They are reported in three classes.

| Class | Source | Change in OAS (bp) | Gap to the second-lowest bond (bp) |
|---|---|---|---|
| — | Production | — | 4.8 |
| Market price | All bonds at the bid / at the ask | +6.4 / −6.5 | 3.5 / 6.1 |
| | SRCH mid for this bond | +1.5 | 3.3 |
| Model choice | $a$ = 0.03 / 0.10 | +0.8 / −0.2 | 4.9 / 4.7 |
| | $\sigma$ −/+ calibration RMSE | +0.5 / −0.5 | 4.8 / 4.8 |
| | $\sigma(t)$ / two factors (this bond only) | −0.2 / −0.4 | — |
| Assumption with a direction | 3PM curve | +3.1 | 4.7 |
| | Skew of −1.6 / +8.1 bp at 50 bp out of the money | +0.8 / −4.0 | 5.1 / 3.0 |
| | 3PM curve and skew of +8.1 bp together | −1.0 | 2.9 |
| | Cancellable-swap rule or refinancing cost | 0.0 to +1.0 | 4.5 to 5.2 |
| | Half of the optimal calls missed | +8.5 | 6.4 |

- **The level is not accurate to 1 bp.** The bid–ask range alone is 16 to 29 bp.
- **The order is more robust than the level.** The deep-dive bond has the lowest OAS in every row. Only one combination of sources was tested, and the bid–ask ranges of the bonds overlap.
- **Evidence against relying on the order.** Babbel and Zenios (1992, pp. 66–67) show the ranking of GNMA securities changing with the prepayment model and the volatility assumption. They add (p. 69) that a ranking within one model is more reliable than the numbers themselves.
- The skew sizes come from other dates (Part II vii). Spreading them over the bonds in proportion to moneyness (50, −2, 72 and 50 bp) is this project's assumption.
- The Treasury par yields may also be from a different time than the bond prices.

**No external OAS yet.** The comparison with Bloomberg waits for terminal access. Order of the comparison: (1) price 99.3805, settlement 11/24; (2) S490 with its date and time; (3) model, $a$ and $\sigma$; (4) call schedule and notice; (5) compounding. One item is changed at a time, the Z-spread first because it does not depend on volatility.

#### viii. Testing

| Test | Result | Test name |
|---|---|---|
| Z-spread vs `scipy.optimize.brentq`, four bonds | To $10^{-7}$ bp | `test_z_spread_matches_scipy_brentq` |
| PDE without the call at the Z-spread = market dirty price | To $10^{-6}$ per 100 | `test_z_spread_matches_the_pde_without_the_call` |
| Semiannual and continuous spreads discount alike at maturity | $10^{-13}$ relative | `test_semiannual_spread_discounts_like_the_continuous_spread` |
| Treasury curve reprices the par yields | To $10^{-12}$ | `test_treasury_curve_reprices_the_par_yields` |
| 3PM curve reprices the OAS1 quotes from 6M to 5Y | To $10^{-10}$ | `test_three_pm_curve_reprices_the_oas1_quotes` |
| 1Y rate implied by SR3 settlements vs OAS1; by SR3 bids vs ICVS | 0.30 and 0.14 bp; tolerance 0.5 | `test_futures_place_oas1_at_3pm_and_icvs_later` |
| Stored results: production values, option value = option cost × sensitivity, lowest bond in every case | Holds | `test_stored_oas_checks` |

### OAS root finding

#### i. Purpose

Find the spread $s$ (the OAS) at which the model dirty price of the callable bond equals the market dirty price: solve $g(s) = P(s) - P_{\text{mkt}} = 0$.

#### ii. Overview

Brent's method on the bracket $s \in [-200, 500]$ bp. Each evaluation of $g$ is one Crank–Nicolson PDE solve. Brent's method keeps a bracket with a sign change, tries inverse quadratic interpolation (or the secant step when only two points are distinct), and falls back to bisection whenever the trial step is not small enough.

#### iii. Data

The market dirty price is BVAL mid 99.3805 plus accrued interest, 100.1583 per 100 face (Bloomberg, 2026-11-23). The curve and $\sigma$ come from Parts I and II.

#### iv. Specification

- `hwoas.numerics.roots.brent(f, lo, hi, xtol=1e-12, max_iter=100)`; raises `ValueError` if $f(lo)$ and $f(hi)$ have the same sign.
- Stopping rule: the bracket half-width falls below $(x_{tol} + 4\varepsilon_{\text{mach}}|s|)/2$, so $|s - s^*| \le x_{tol} + 4\varepsilon_{\text{mach}}|s|$.
- `solve_oas` uses $x_{tol} = 10^{-12}$ in $s$ (decimal), i.e. $10^{-8}$ bp. `scripts/checks/oas_error_budget.py` uses the same tolerance on a $\pm 2$ bp bracket around the production OAS.

#### v. Rationale

- **Not in the lecture notes.** None of the 12 numerical analysis lectures covers root finding. The FixedIncome notes do not define the OAS; they mention only the Z-spread, as a spread over the Treasury curve (5.2).
- **Industry standard.** QuantLib's `CallableBond::OAS` uses its `Brent` solver; SciPy's documentation describes `brentq` as generally the best of its scalar root finders.
- **Guaranteed convergence.** The bracket always holds a sign change, so the method cannot diverge. Brent (1971, abstract) states that convergence is usually superlinear and never much slower than bisection.
- **The root exists and is unique.** (This project's own argument; that the issuer's rule gives the lowest value over all rules is also stated by Kalotay, Williams and Fabozzi, 1993, p. 46.) Fix a call rule $\tau$. The value $V_\tau(s)$ is the expectation of positive cash flows, each multiplied by $e^{-s t}$ with $t > 0$, so it is continuous and strictly decreasing in $s$. The issuer takes the smallest value, $V(s) = \min_\tau V_\tau(s)$. For $s_1 < s_2$ let $\tau_1$ be optimal at $s_1$; then

$$
\begin{aligned}
V(s_2) &\le V_{\tau_1}(s_2) < V_{\tau_1}(s_1) = V(s_1)
\end{aligned}
$$

  $V(s) \to \infty$ as $s \to -\infty$ and $V(s) \to 0$ as $s \to \infty$, so every positive price has exactly one OAS. The argument needs the spread on both sides of the call comparison, including the notice period, which is how the model is built. It does not cover `call_threshold` > 0, where the rule is not optimal, and it is about the model, not the discretized scheme. For the scheme, the price falls at every step from 102.84 at −200 bp to 89.30 at 500 bp (`results/oas_monotonicity.csv`).
- **No derivative.** $\partial P/\partial s$ would cost an extra PDE solve per step (or a finite difference with its own error). Brent needs only $g$.
- **Fast.** Superlinear near the root: 9 PDE solves from the $[-200, 500]$ bp bracket to $10^{-8}$ bp.

#### vi. Alternatives

| Method | Status |
|---|---|
| Bisection | Same guarantee, but about 36 PDE solves for the same tolerance |
| Newton / secant | Fast, but no bracket, so no convergence guarantee; Newton needs $\partial P/\partial s$ |
| Illinois (regula falsi with halving) | Used until 2026-12-18, removed 2026-12-19. Same OAS to $3 \times 10^{-9}$ bp, also 9 PDE solves; less common in production libraries |
| `scipy.optimize.brentq` | Test benchmark only |

#### vii. Assumptions and Limitations

- The bracket $[-200, 500]$ bp must contain the root; a price outside the range raises an error instead of extrapolating.
- The tolerance bounds the error in $s$ for the discretized model only. The grid error in the OAS (0.021 bp) is about $10^6$ times larger, so the root tolerance is not a binding source of error.

#### viii. Testing

| Test | Result | Test name |
|---|---|---|
| Polynomials, monotone and nearly flat functions vs `scipy.optimize.brentq` | Agree to $10^{-13}$ | `test_brent_matches_scipy_brentq` |
| Known roots ($x^3 - 2x - 5$, $\sqrt 2$) | To $10^{-12}$ | `test_brent_known_root` |
| Root at an end point; reversed bracket | Exact; same root | `test_brent_root_at_end_point`, `test_brent_bracket_order_does_not_matter` |
| Same signs at both ends | `ValueError` | `test_brent_same_sign_raises` |
| Error within $x_{tol}$ for $x_{tol} = 10^{-4}, 10^{-8}, 10^{-12}$ | Holds | `test_brent_xtol_is_respected` |
| OAS by Brent vs `scipy.optimize.brentq` (coarse grid) | Agree to $10^{-6}$ bp | `test_oas_brent_agrees_with_brentq` |
| Model price at the OAS = market price | To $10^{-6}$ | `test_oas_reprices_market_price` |
| Price falls strictly in the spread, −200 to 500 bp, four bonds (coarse grid) | Holds | `test_price_falls_strictly_with_the_spread` |

### Duration: street convention vs model

#### i. Purpose

Show what the model adds to risk measurement: compare the effective duration from the PDE with the durations a desk gets from street-convention yields (to maturity, to first call, to worst) on the same bond and prices.

#### ii. Overview

`scripts/duration_comparison.py` takes the PDE dirty price of the callable at each parallel shift of the zero curve (−175 to +175 bp, 25 bp steps, OAS fixed), treats it as the market price, solves for the yield to maturity, to every call date and to worst (Brent), and computes the modified duration of each cash-flow stream. The effective duration is the central difference of the PDE price over the neighbouring shifts (±25 bp).

#### iii. Data

`results/price_vs_shift.csv` (from `run_callable.py`); bond terms from `fhlb_deep_dive_terms_2026-11-23.csv`.

#### iv. Specification

- `pricing.conventions`: price–yield relation $P = \sum_i CF_i (1 + y/2)^{-n_i}$, $n_i = D_{30/360}(\text{settlement}, t_i)/180$; modified duration $D = \frac{1}{P}\sum_i \frac{n_i}{2} CF_i (1+y/2)^{-n_i-1}$.
- Redemption on a call date: coupons paid up to that date plus par, plus accrued interest when the call date is off the coupon cycle (12/28 and 6/28 dates).
- Yield to worst: the lowest yield over all 8 call dates and maturity.
- Effective duration: $D_{\text{eff}} = (P_{-} - P_{+})/(2\,\Delta y\,P_0)$, $\Delta y = 25$ bp.
- Outputs `results/duration_comparison.csv`, `figures/duration_comparison.png` (the yield-to-worst jump is placed where the interpolated PDE price crosses par clean, −39.9 bp).

Results (years):

| Shift (bp) | Model effective | Yield to worst | To maturity | To first call |
|---|---|---|---|---|
| −100 | 1.18 | 0.82 (first call) | 2.61 | 0.82 |
| −50 | 1.40 | 0.81 (first call) | 2.60 | 0.81 |
| 0 (today) | 1.66 | 2.60 (maturity) | 2.60 | 0.81 |
| +100 | 2.16 | 2.59 (maturity) | 2.59 | 0.80 |

#### v. Rationale

- Yield to worst is the market's quick convention for callables: it assumes the bond is either called on the worst date or never called. At today's price (clean 99.38, below par) the worst date is maturity, so it reports 2.60 years, 56% above the model's 1.66.
- The worst date switches from maturity to the first call when the clean price crosses par (about −40 bp here), so the convention's duration jumps from 2.60 to 0.81. The model's duration moves smoothly (0.96 to 2.41 over ±175 bp) because it values both outcomes under the calibrated volatility; this is the negative convexity on the previous slide.
- No new numerics: the yields use the project's Brent solver; the durations use existing PDE prices.

#### vi. Alternatives

| Alternative | Status |
|---|---|
| Bloomberg YAS yield-to-worst duration as a benchmark | Not in the screenshot set; computed here from the street-convention formula |
| Effective duration from a finer shift grid | The ±25 bp central difference matches `risk_deep_dive.csv` (1.662); a finer grid would only move the curve slightly |

#### vii. Assumptions and Limitations

- Parallel shifts only; the model price stands in for the market price at each shift.
- Street convention here uses 30/360 periods from settlement and fractional-period compounding; Bloomberg's exact yield conventions may differ slightly.
- Durations by yield (street) and by zero-curve shift (model) are measured against different rates; for the no-call bond at its model price (101.41) the two give 2.61 by yield and 2.67 by curve shift, so the comparison is accurate to about 0.06 years.

#### viii. Testing

| Test | Result | Test name |
|---|---|---|
| Cash flows to maturity = bond cash flows; first period 124/180 | Exact | `test_flows_to_maturity_match_bond_cash_flows` |
| Mid-period call pays par + 3 months' accrued | Exact | `test_flows_to_mid_period_call_include_accrued` |
| Price → yield → price; analytic duration = finite difference | $10^{-9}$; $10^{-7}$ relative | `test_yield_round_trip_and_duration` |
| Worst date: maturity below par, first call above par | Holds | `test_yield_to_worst_picks_maturity_below_par_and_first_call_above` |
| Effective duration at 0 bp = `risk_deep_dive.csv` | To $10^{-3}$ | `test_effective_duration_column_matches_risk_results` |

### Peer relative value

#### i. Purpose

Put the deep-dive bond's OAS in context: compare it with FHLB callables of nearly the same maturity, priced on the same date with the same curve and volatility.

#### ii. Overview

For each bond, solve the OAS (callable PDE + Brent) and the Z-spread (discounted cash flows + Brent) at the BVAL bid, mid and ask prices; the option cost is Z-spread − OAS. The deep-dive bond's rows are read from `results/oas_deep_dive.csv`; the three peers are computed by `scripts/peer_oas.py`.

#### iii. Data

Bloomberg, 2026-11-23, screenshots 31–33 and 40–45 (DES, DES Schedules, HP). Peers are the three FHLB callables in the screenshot set whose maturity is closest to 09/28/29. All are FHLB unsecured, fixed, semiannual, 30/360, callable quarterly at 100 on discrete dates after a one-year lockout. Prices are the 11/23/26 row of the HP table (not the live price in the header). Stored in `data/raw/bloomberg/fhlb_peers_2026-11-23.csv`.

| Bond | CUSIP | Accrual / 1st coupon | Calls (quarterly, at 100) | Amount (USD mm) | BVAL bid / ask |
|---|---|---|---|---|---|
| FHLB 5 09/28/29 (deep dive) | 3130BCAL7 | 09/28/26 / 03/28/27 | 09/28/27–06/28/29 | 106.5 | 99.273 / 99.488 |
| FHLB 4½ 08/27/29 | 3130BBW84 | 08/27/26 / 02/27/27 | 08/27/27–05/27/29 | 50 | 98.161 / 98.379 |
| FHLB 5.22 08/29/29 | 3130BCF32 | 09/29/26 / 03/29/27 | 09/29/27–06/29/29 | 50 | 99.606 / 99.766 |
| FHLB 5 06/29/29 | 3130BCBW2 | 09/29/26 / 03/29/27 | 09/29/27–03/29/29 | 45 | 99.293 / 99.470 |

#### iv. Specification

- `pricing.bonds.load_peers()` builds a `CallableBond` per row; `semiannual_dates(first, maturity)` generates coupon dates every 6 months and appends the maturity when it is off the cycle.
- `CallableBond.cashflows()`: each coupon is $100\,c\,D_{30/360}(t_{i-1}, t_i)/360$ with $t_0$ the accrual date. This equals $100c/2$ for a full period (all coupons of the deep-dive bond, unchanged) and gives a short final coupon for 5.22 08/29/29 (150 days, 2.175) and 5 06/29/29 (90 days, 1.25).
- Curve from Part I; $a$ = 0.0854 and $\sigma$ = 131.46 bp from Part II ($\sigma$ calibrated to the deep-dive bond's co-terminal swaptions), used for every bond.
- Output `results/peer_oas.csv` (bond, CUSIP, coupon, maturity, first call, price source, clean price, OAS, Z-spread, option cost); `figures/peer_spreads.png` (mid-price Z-spread split into OAS and option cost; whisker = OAS from the ask to the bid price).

Results (bp, mid price):

| Bond | Mid price | OAS (ask–bid) | Option cost | Z-spread |
|---|---|---|---|---|
| FHLB 5 09/28/29 | 99.3805 | 22.7 (16.2–29.1) | 46.6 | 69.3 |
| FHLB 4½ 08/27/29 | 98.270 | 37.1 (31.4–42.7) | 26.6 | 63.7 |
| FHLB 5.22 08/29/29 | 99.686 | 27.4 (22.2–32.6) | 52.3 | 79.8 |
| FHLB 5 06/29/29 | 99.3815 | 29.5 (23.9–35.0) | 41.6 | 71.1 |

#### v. Rationale

- The OAS removes the value of the call, so it is the spread that can be compared across bonds with different coupons and call schedules; the Z-spread mixes credit and liquidity with option value (Z-spread minus OAS ranges from 27 to 52 bp here).
- Same issuer, same structure (quarterly Bermudan after one year) and maturities within 3 months keep the comparison close to like-for-like, using data already in the project.
- The option cost moves with coupon and call schedule as expected: lowest for the 4½% bond (price 98.27, the call is out of the money), highest for the 5.22% bond.

#### vi. Alternatives

| Alternative | Status |
|---|---|
| Re-calibrate $\sigma$ to each bond's own co-terminal swaptions | Not done: the call dates differ by only 1–3 months, so each bond's co-terminal swaptions would be interpolated from the same VCUB quotes. A common $\sigma$ keeps the model identical across bonds, so OAS differences come from prices and terms only |
| Compare Z-spreads or yields | Not comparable across call features (see v) |
| Larger peer set (other maturities, FFCB / FNMA) | Not in the screenshot set; would need a curve of OAS by maturity |

#### vii. Assumptions and Limitations

- One $\sigma$ for all four bonds, calibrated to the deep-dive bond's call dates; the peers' call dates differ by 1–3 months. The $\sigma$ sensitivity of the deep-dive OAS (error budget) shows the size of this effect: a change in $\sigma$ moves each bond's OAS and option cost in opposite directions by the same amount.
- The model uses at-the-money normal vols. The 4½% bond's call is further out of the money, so a volatility skew would change its option cost more than the others'. Part of its higher OAS may reflect this.
- BVAL bid/ask are evaluated prices, not trades. At mid the deep-dive bond has the lowest OAS (4.8–14.4 bp below the peers), but its ask–bid OAS range overlaps those of 5.22 08/29/29 and 5 06/29/29; only the gap to the 4½% bond is larger than the bid–ask range.
- Issue sizes differ (45–106.5 USD mm); liquidity is not modelled.
- The short final coupon is computed with 30/360 accrual from the last regular date; the Bloomberg Coupons page was not captured to confirm it.

#### viii. Testing

| Test | Result | Test name |
|---|---|---|
| Peer terms load; bid < mid < ask; last call before maturity | Holds | `test_peer_terms_loaded` |
| Short final coupon (150 and 90 days, 30/360); on-cycle bond has equal coupons | Exact | `test_short_final_coupon_30_360` |
| Deep-dive cash flows unchanged by the 30/360 coupon formula | Exact | `test_deep_dive_cash_flows_unchanged` |
| Each peer: model price at the OAS = market dirty price; closed-form discounting at the Z-spread = market dirty price; Z-spread > OAS | To $10^{-6}$ | `test_peer_reprices_at_oas_and_z_spread` |

### Investor analysis: ranking, relative value and hedge

#### i. Purpose

Answer what a buyer of the bond asks: is its spread thin against comparable bonds, does that answer survive other assumptions, how much is lost when rates move, and how is the bond hedged.

#### ii. Overview

`scripts/investor_analysis.py` re-solves the OAS of the four FHLB bonds under other volatilities and issuer behaviour, compares their terms, spreads and risk, and computes key-rate durations and a SOFR swap hedge for the deep-dive bond. The risk formulas (DV01, effective duration and convexity, key-rate DV01s, vega, par swaps, hedge ratios) are in `src/hwoas/pricing/risk.py`.

#### iii. Data

Bond terms and BVAL prices as in the peer section; SOFR curve and $\sigma$ from Parts I and II; Treasury par yields of 11/23/2026 (`data/raw/treasury`).

#### iv. Specification

- **Issuer call threshold.** `CallableBond.call_threshold` = $\delta$ (points per 100): on a notice date the issuer calls only where $V > K\,P\,e^{-s\tau} + \delta$. $\delta = 0$ is the optimal rule.
- **Moneyness** = coupon − forward swap rate from the first call date to maturity.
- **Treasury spread** = street yield to maturity − par yield interpolated linearly to the maturity; not option-adjusted.
- **Buy new** = peer OAS at its ask − deep-dive OAS at its ask. **Switch** = peer OAS at its ask − deep-dive OAS at its bid.
- **Richer by** (model price gap) = market price of the deep-dive bond − its model price at the peer's OAS.
- **Break-even $\sigma$ gap** = how far $\sigma$ must fall for the deep-dive bond alone before its OAS equals the peer's.
- **Key rates**: zero-rate bumps at 1, 2 and 3 years, linear in between and flat outside, so that they sum to a parallel shift; ±10 bp central difference at fixed OAS.
- **Hedge**: pay-fixed annual SOFR par swaps of 1, 2 and 3 years; the notionals solve a $3 \times 3$ system (project LU) that matches the three key-rate DV01s.
- **Hedged P&L**: instantaneous parallel shift at fixed OAS and $\sigma$; the swaps are repriced in full and not rebalanced.
- **$\sigma$ per swaption**: each co-terminal swaption fitted on its own.
- Outputs `results/ranking_robustness.csv`, `results/switch_analysis.csv`, `results/relative_value.csv`, `results/hedge_deep_dive.csv`, `results/hedged_pnl.csv`, `results/swaption_sigma.csv`.

OAS difference against the deep-dive bond at tradable sides (bp):

| | 5.22 08/29/29 | 5 06/29/29 | 4½ 08/27/29 |
|---|---|---|---|
| Buy new | +6.1 | +7.8 | +15.2 |
| Switch out of the deep-dive bond | −6.8 | −5.1 | +2.3 |

The signs are the same with call thresholds of 0.25 and 0.5.

OAS (bp, mid price):

| Case | 5 09/28/29 | 5.22 08/29/29 | 5 06/29/29 | 4½ 08/27/29 |
|---|---|---|---|---|
| Base | 22.7 | 27.4 | 29.5 | 37.1 |
| $\sigma$ × 0.8 | 34.4 | 39.2 | 40.2 | 46.3 |
| $\sigma$ × 1.2 | 10.7 | 15.6 | 18.7 | 27.1 |
| Threshold 0.25 | 25.7 | 30.8 | 32.7 | 39.5 |
| Threshold 0.5 | 30.8 | 36.3 | 39.7 | 43.2 |

Relative value (mid price):

| | 5 09/28/29 | 5.22 08/29/29 | 5 06/29/29 | 4½ 08/27/29 |
|---|---|---|---|---|
| Moneyness (bp) | 50 | 72 | 50 | −2 |
| Effective duration (years) | 1.66 | 1.54 | 1.59 | 1.93 |
| Treasury spread (bp) | 55 | 67 | 59 | 50 |
| Z-spread (bp) | 69.3 | 79.8 | 71.1 | 63.7 |
| Option cost (bp) | 46.6 | 52.3 | 41.6 | 26.6 |
| OAS (bp) | 22.7 | 27.4 | 29.5 | 37.1 |
| Deep-dive bond richer by (per 100) | — | 0.08 | 0.12 | 0.25 |
| Break-even $\sigma$ gap (bp) | — | 11 | 15 | 32 |

Hedge of USD 10 million face: DV01 USD 1,667 per bp; key-rate durations 0.50 / 0.47 / 0.70 years (1Y / 2Y / 3Y); swaps of USD 4.79 / 2.33 / 2.55 million, or USD 5.81 million of the 3Y swap alone; vega −USD 753 per +1 bp of $\sigma$. After the matched swaps the position still loses USD 27,000 / 26,000 for −100 / +100 bp and USD 95,000 / 90,000 for −200 / +200 bp.

#### v. Rationale

- **The conclusion is stated at tradable sides.** Overlapping bid–ask ranges are not a test: a buyer pays both asks, a holder sells at the bid. New money gets more model OAS in all three peers; a holder gains only by moving to the 4½% bond, and only 2 bp.
- **The level of the OAS is not reliable.** A 20% change in $\sigma$ moves the OAS by about 12 bp, more than twice the gap to the next bond, but moves all four bonds together.
- **A common $\sigma$ shock is a weak test**, so two tests that treat the bonds differently are added: the call threshold, whose effect depends on moneyness, and the break-even $\sigma$ gap, which moves one bond only.
- **The two 5% bonds are the cleanest pair**: same moneyness (50 bp) and nearly the same clean price. In the model's decomposition the 6.8 bp OAS gap is 5.0 bp of option cost and 1.8 bp of Z-spread. This is an identity, not evidence of mispricing: the deep-dive bond has one more call date, matures three months later and is more than twice the size, so liquidity could explain a lower OAS.
- **The break-even $\sigma$ gaps (11, 15, 32 bp) are compared with the spread of the per-swaption $\sigma$ (129.4–133.1 bp)**, not with the calibration RMSE: the RMSE is in swaption normal vol, a different quantity.
- **Three key rates** span the bond's cash flows, which end in 2.8 years.

#### vi. Alternatives

| Alternative | Status |
|---|---|
| Threshold of 1 point per 100 | Not reported: too large to be a plausible refinancing hurdle for this bond, whose call is worth 1.25 |
| Comparison with yield-to-worst hedging | Not used on the web page: callable desks hedge with option-adjusted duration |
| Volatility skew by strike | Needs swaption quotes away from the money (Part II vii) |
| Hedging vega with a swaption | Not sized: exposure is reported only |

#### vii. Assumptions and Limitations

- The 0.25 and 0.5 thresholds are scenarios, not estimates of how FHLB behaves.
- The per-swaption range covers at-the-money quotes only. There is no skew data for this date; with skew sizes from other dates the first bond keeps the lowest OAS, by 3.0 bp or more (`results/oas_uncertainty.csv`).
- Callable bonds have their own Bermudan volatility. A U.S. Treasury TBAC example (April 2024, 5-year non-call 1-year) shows it 4 bp below the European market; the same gap here would raise the OAS by about 2 bp.
- BVAL bid and ask are evaluated prices, so real switching costs may be larger.
- Four bonds on one date do not support statistical inference.
- The Treasury spread ignores the call and the difference between par yields and the bond's own cash flows.
- The hedge is static. The effective duration changes by about 8% for each 25 bp, so the notionals must be reset as rates move; intervals are compared in the next section. Negative convexity, vega and spread risk are not hedged.
- The OAS has not been compared with Bloomberg.

#### viii. Testing

| Test | Result | Test name |
|---|---|---|
| Price rises with the threshold; a threshold never reached gives the no-call price | To $10^{-4}$ | `test_call_threshold_moves_price_from_optimal_call_to_bullet` |
| Key-rate bumps sum to a parallel shift | To $10^{-14}$ | `test_key_rate_bumps_sum_to_parallel_shift` |
| Buy-new and switch use the ask and bid sides stated above | Exact | `test_switch_uses_tradable_sides` |
| Risk formulas on a quadratic price function with known duration and convexity | $10^{-12}$; $10^{-8}$ relative | `test_central_differences_are_exact_for_a_quadratic_price` |
| Bond without the call: duration and convexity by PDE vs present-value-weighted times | $2 \times 10^{-5}$; $2 \times 10^{-3}$ relative | `test_bond_without_the_call_matches_its_closed_form` |
| Par swaps are worth zero at the start; the hedge offsets every key-rate DV01 | $10^{-12}$; $10^{-15}$ | `test_par_swap_is_worth_zero_and_payer_gains_when_rates_rise`, `test_hedge_offsets_every_key_rate` |
| The hedged position loses in both directions and by less than 45% of the unhedged move | Holds | `test_hedge_leaves_only_negative_convexity` |
| Stored results agree with `peer_oas.csv` and `risk_deep_dive.csv`; the deep-dive bond has the lowest OAS in every case | Holds | `test_stored_results_are_consistent` |

### Duration and hedge checks

#### i. Purpose

Test whether the effective duration and the swap hedge are good enough for a hedging decision: the definition, the price changes that followed, the choice of three swaps, how often to reset them, and what remains unhedged.

#### ii. Overview

`scripts/checks/hedge_checks.py` has five stages. `duration` recomputes the duration under other conventions. `backtest` compares daily BVAL price changes with the changes the model predicts. `curve_moves` applies every Treasury curve change of 2026 to the hedged bond. `rebalancing` resets the swaps at different intervals. `overlay` adds receiver swaptions.

#### iii. Data

- BVAL bid and ask of six FHLB bonds, 16 dates from 10/30 to 11/23/2026 (15 daily changes).
- Treasury par yields, daily, 1/2 to 11/23/2026. The data have no SOFR curve before 11/23, so Treasury changes stand in for SOFR changes.
- Curve, $a$ and $\sigma$ from Parts I and II.

#### iv. Specification

- Prices by quadrature over the notice dates (201 nodes), which agrees with the PDE to 0.02 bp of OAS.
- A curve move adds the change of the Treasury yields at 1M, 3M, 6M, 1Y, 2Y, 3Y and 5Y to the SOFR zero rates, linear in between. OAS and $\sigma$ are fixed. Moves are instantaneous: no carry and no passage of time.
- Hedges: pay-fixed par swaps for USD 10 million of bonds. The 1Y+2Y+3Y hedge matches three key-rate DV01s (project LU); one swap alone matches the total DV01; two more 3Y hedges match the duration by yield to maturity (2.60) and to first call (0.81).
- Backtest: slope $b$ of actual on predicted price changes through the origin, $b = \sum x_i y_i / \sum x_i^2$, with its OLS standard error. A correct duration gives $b = 1$.
- Rebalancing: every 21-day window of 2026, 203 overlapping windows.
- Overlay: receiver swaption at the money, first call date into the swap to maturity, notional matching the vega; the three swaps are solved again.
- Outputs `results/duration_checks.csv`, `duration_backtest.csv`, `hedge_curve_moves.csv`, `hedge_buckets.csv`, `hedge_rebalancing.csv`, `hedge_overlay.csv`.

Effective duration (years):

| Convention | Duration |
|---|---|
| Zero rates ±25 bp, $\sigma$ fixed (production) | 1.66 |
| Bump of 5 to 100 bp | 1.66 |
| OIS par quotes ±25 bp, $\sigma$ fixed / recalibrated to the same normal vols | 1.61 / 1.61 |
| $a$ = 0.03 / 0.10, $\sigma$ recalibrated | 1.67 / 1.66 |
| $\sigma$ × 0.8 / × 1.2 | 1.71 / 1.63 |
| $\sigma$ proportional to the square root of the rate level / to the rate level | 1.77 / 1.88 |

Slope of actual on predicted daily price changes (standard error):

| Bond | Model | Same bond without the call |
|---|---|---|
| **5 09/28/29** | **0.93 (0.15)** | **0.53 (0.10)** |
| 5.22 08/29/29 | 0.89 (0.16) | 0.47 (0.10) |
| 5 06/29/29 | 0.98 (0.25) | 0.59 (0.16) |
| 4½ 08/27/29 | 1.03 (0.12) | 0.73 (0.09) |
| 4.223 05/07/29 | 1.11 (0.06) | 0.88 (0.05) |
| 4 03/23/29 | 1.16 (0.07) | 0.97 (0.06) |

Hedged P&L under the curve moves of 2026 (USD, 10 million face; root mean square, and share of the unhedged sum of squares removed):

| Hedge | 1 day | 5 days | 21 days, never reset |
|---|---|---|---|
| None | 7,839 | 16,816 | 39,372 |
| **1Y+2Y+3Y, key rates matched** | **295 (99.9%)** | **795 (99.8%)** | **3,826 (99.1%)** |
| 2Y only | 1,735 (95.1%) | 2,903 (97.0%) | 3,809 (99.1%) |
| 3Y only | 1,784 (94.8%) | 3,310 (96.1%) | 6,560 (97.2%) |
| 3Y, duration by yield to maturity | 6,222 (37.0%) | 12,268 (46.8%) | 26,106 (56.0%) |
| 3Y, duration by yield to first call | 3,698 (77.8%) | 8,208 (76.2%) | 19,860 (74.6%) |

| Swaps reset every | 1 day | 5 days | 10 days | 21 days |
|---|---|---|---|---|
| Root mean square, 21 days (USD) | 2,255 | 2,022 | 2,416 | 3,826 |
| Mean | −2,056 | −1,589 | −1,740 | −2,115 |
| Worst window | −5,206 | −9,065 | −8,711 | −17,918 |

#### v. Rationale

- **Effective duration is the standard measure for bonds with embedded options.** MSCI (p. 16) states that modified duration is not proper for them and uses a one-factor Hull–White model calibrated to swaptions (p. 11), the same model class as here. Freddie Mac (2025 Form 10-K, p. 70) measures its interest-rate risk with effective duration and convexity. Kalotay, Williams and Fabozzi (1993, p. 45) give the central difference used here, with accrued interest in the price. Sarkar and Hong (2004, abstract) also find, on monthly corporate bond prices, that the call feature shortens duration, except for low-grade bonds.
- **OAS fixed.** Freddie Mac's rate-shock measure assumes that spreads are constant and that nothing is rebalanced (p. 71). The backtest supports the result for this bond: the slope is within one standard error of 1, while the duration without the call is rejected by more than four standard errors.
- **Curve bumped.** MSCI (p. 17, ±5 bp) and ICE (p. 42) shift the par curve; this project shifts zero rates. The difference is 0.05 years. Zero rates are kept because the key-rate bumps then add up to the parallel shift exactly.
- **Key rates and swaps.** ICE (p. 37) builds a basket of par bonds or swaps whose key-rate durations match those of each bond, and resets it monthly. Its nodes are 6M, 2Y and 5Y and MSCI's are 6M, 1Y, 2Y and 5Y. The bond matures in 2.85 years, so 1Y, 2Y and 3Y are used here.
- **Weekly reset is a reasonable choice.** It has the lowest root mean square of the four intervals; the daily reset has the best worst case. Transaction costs are not included and favour fewer resets.
- **The loss is the price of the option sold.** The mean loss of USD 2,000 a month under a daily reset is the cost of negative convexity. The option cost of 46.6 bp a year pays about USD 3,900 a month. The 2Y yield moved by 83 bp a year in 2026, against an implied normal vol near 120 bp, so a loss below the premium is expected. This compares orders of magnitude, not a backtest of returns.

#### vi. Alternatives

| Alternative | Status |
|---|---|
| Duration by yield to maturity or to worst | Rejected for hedging: at 2.60 years it hedges 56% too much and removes 37% of the daily risk |
| $\sigma$ moving with the rate level | ICE uses a lognormal short-rate model (p. 42), and so do Kalotay, Williams and Fabozzi (1993, pp. 38–39). It would raise the duration to as much as 1.88. Kept as an uncertainty: 15 daily changes cannot separate 1.66 from 1.88 |
| 2Y swap only | Simplest hedge, almost as good over 21 days; five times the daily error of three swaps |
| More swaps (10M, 18M) | Would remove the bucket mismatch in vii; not needed for the curve moves of 2026 |
| Vega-matched receiver swaptions | USD 12.2 million of 0.85Y × 2Y receivers cost about USD 99,000, or 0.99 points against an option value of 1.25. Net convexity turns positive: +13,900 / +13,800 for ∓100 bp instead of −26,800 / −25,500. This gives back most of the option premium the investor is paid for |

#### vii. Assumptions and Limitations

- **The three-swap result is flattering.** The curve moves are linear between 1Y, 2Y and 3Y, the same nodes as the hedge. For moves of a single OIS quote the hedge leaves USD −261 per bp at 10M, +381 at 1Y, −208 at 18M and +131 at 2Y (`results/hedge_buckets.csv`). These nearly cancel when neighbouring rates move together.
- **The backtest is short and noisy.** 15 changes, evaluated prices, and Treasury yields taken at a different time of day than BVAL. It rejects the duration without the call for the bonds near the money; it does not validate the model to two decimals.
- **For the two bonds furthest out of the money the model duration looks 11 to 16% too low** (slopes 1.11 and 1.16, about two standard errors from 1). Volatility that rises with rates would work in this direction. The deep-dive bond does not show it.
- Swap spreads, OAS and $\sigma$ are fixed. A 1 bp rise of the OAS costs about USD 1,700 and a 1 bp rise of $\sigma$ about USD 750, and the swaps hedge neither.
- Overlapping 21-day windows are not independent. No bid–ask cost, margin or funding is included.

#### viii. Testing

| Test | Result | Test name |
|---|---|---|
| Moved curves equal the production parallel and key-rate bumps | $10^{-14}$ relative | `test_flat_and_key_rate_moves_match_the_production_bumps` |
| No Treasury data after the trade date | Exact | `test_treasury_history_stops_at_the_trade_date` |
| Swap notionals vs `numpy.linalg.solve` and vs `hedge_deep_dive.csv` | $10^{-12}$; USD 0.01 million | `test_swaps_start_at_zero_and_hedge_matches_the_key_rates` |
| Slope and standard error vs `numpy.linalg.lstsq` | $10^{-12}$ | `test_slope_fit_matches_numpy` |
| Stored results: duration, backtest, hedges, buckets, rebalancing, overlay | Holds | `test_stored_duration_and_backtest`, `test_stored_hedges` |

### Pricing from comparable bonds

#### i. Purpose

Run the valuation in the evaluator's direction: from the prices of comparable bonds to a price for FHLB 5 09/28/29, without using the bond's own price. The same numbers answer a price challenge.

#### ii. Overview

1. Solve the OAS of five FHLB callables from their BVAL mid prices (callable PDE + Brent).
2. Fit a least-squares line of OAS on moneyness.
3. Read the target bond's OAS from the line at its own moneyness.
4. Price the target bond with the PDE at that OAS.
5. Check the result against the closest comparable, a line on effective duration, and the recent price gap to the closest comparable.

Implemented in `scripts/pricing_analysis.py`; the line fit is `numerics.regression.fit_line`.

#### iii. Data

- Target and three comparables: as in the peer section.
- Two more comparables, FHLB 4 03/23/29 and FHLB 4.223 05/07/29 (screenshots 34–39): `data/raw/bloomberg/fhlb_peers_extended_2026-11-23.csv`. Both were already on the project's list of selected bonds in `data/DATA_SOURCES.md`. The sixth bond on that list, FHLB 5.25 10/15/29, is not used: there is no screenshot of it.
- Daily BVAL bid and ask of all six bonds, 10/30 to 11/23/2026 (HP pages): `data/raw/bloomberg/fhlb_bval_history_2026-10-30_2026-11-23.csv`. Prices after the valuation date (11/24, 11/25) are on the screenshots but are left out.
- SOFR curve and $\sigma$ from Parts I and II.

#### iv. Specification

With $m_i$ the moneyness of comparable $i$ (coupon − forward swap rate from the first call date to maturity) and $s_i$ its OAS:

$$
\begin{aligned}
(\hat\beta_0, \hat\beta_1) &= \arg\min_{\beta_0, \beta_1} \sum_{i=1}^{5} (s_i - \beta_0 - \beta_1 m_i)^2 \\
\hat s &= \hat\beta_0 + \hat\beta_1 m_{\text{target}} \\
\hat P &= P_{\text{PDE}}(\hat s) - \text{accrued interest}
\end{aligned}
$$

- The line solves the normal equations $X^\top X \beta = X^\top y$ with the project LU; $x$ is centred at its mean. All bonds have equal weight.
- **Closest comparable**: FHLB 5 06/29/29, same coupon and moneyness. **Average gap**: its mid plus the mean daily gap between the two 5% bonds from 11/2 to 11/20/2026.
- **Range** = lowest to highest price of the four methods at the calibrated $\sigma$.
- **Leave-one-out**: each comparable is priced from a line through the other four and compared with its own BVAL mid.
- **Price challenge**: a quoted clean price is converted to an OAS, and to the parallel rate rise or $\sigma$ rise that would explain it alone with the OAS held at its value at the BVAL mid. The quotes 99.25 and 99.00 are hypothetical.
- Outputs `results/pricing_comparables.csv`, `pricing_estimates.csv`, `pricing_leave_one_out.csv`, `pricing_challenges.csv`, `pricing_price_gap.csv`.

Comparables (BVAL mid):

| Bond | Moneyness (bp) | Duration (years) | OAS (bp) | Target price at this OAS |
|---|---|---|---|---|
| 5.22 08/29/29 | 71.7 | 1.54 | 27.4 | 99.300 |
| 5 06/29/29 (closest) | 49.6 | 1.59 | 29.5 | 99.265 |
| 4½ 08/27/29 | −1.6 | 1.93 | 37.1 | 99.134 |
| 4.223 05/07/29 | −33.3 | 1.88 | 40.6 | 99.073 |
| 4 03/23/29 | −56.6 | 1.89 | 42.2 | 99.044 |

Target bond (moneyness 49.6 bp; BVAL mid 99.3805, OAS 22.7 bp):

| Method | OAS (bp) | Clean price | Largest residual (bp) |
|---|---|---|---|
| **Line on moneyness** | 30.1 | **99.256** | 0.8 |
| Line on duration | 31.9 | 99.224 | 3.7 |
| Closest comparable | 29.5 | 99.265 | — |
| Average gap | 26.3 | 99.319 | — |

The model-implied price is 99.26, range 99.22–99.32, which is 0.12 below the BVAL mid.

| Hypothetical quote | Implied OAS (bp) | Rate rise alone (bp) | $\sigma$ rise alone (bp) | Reading |
|---|---|---|---|---|
| 99.25 | 30.4 | 7.7 | 17.3 | On the line (30.1): supported, review the price |
| 99.00 | 44.7 | 22.1 | 50.3 | Above all five comparables (27.4–42.2): keep, ask for a trade or quote |

#### v. Rationale

- **OAS, not price or yield, is carried from one bond to another**: it removes the value of each bond's own call schedule. Differences in maturity and number of calls are priced by the PDE and are not adjusted a second time.
- **A line instead of weights.** Weights for individual comparables would be subjective. Bloomberg's BVAL document shows an agency callable priced from a fitted line of OAS over the issuer's callable bonds (Figure 4).
- **Moneyness on the axis** is a choice of this project; BVAL uses duration. It fits these five bonds better (largest residual 0.8 against 3.7 bp), and it does not depend on the target's price, while its effective duration does. The choice was made after seeing the data of 11/23; it also holds on the 15 earlier dates (next section). Both results are reported.
- **The estimate barely depends on $\sigma$**: 99.267 / 99.256 / 99.245 for $\sigma$ × 0.8 / 1 / 1.2, although the OAS level moves by about 11 bp. The same $\sigma$ is used to infer the OAS and to price, so most of its effect cancels.
- **Regression by the normal equations** is the method of the course (Numerical analysis notes, 10/01, "Regression"). With two parameters and centred $x$ the system is diagonal, so squaring the condition number does no harm.

Comparison with BVAL (public document of March 2024). The method follows its idea and does not reproduce it:

| | BVAL | This project |
|---|---|---|
| Benchmark curve | Issuer's own non-callable curve | SOFR OIS |
| Axis | Duration | Moneyness (duration as a check) |
| Bonds | Many callables of the issuer | Five |
| Size and age of issue | Adjusted | Not adjusted |

OAS levels are therefore not comparable with Bloomberg's.

#### vi. Alternatives

| Alternative | Status |
|---|---|
| Subjective weights (e.g. 60/30/10 on three bonds) | Rejected: gives 99.26 but the weights cannot be justified from data |
| Liquidity weights by days observed (S&P Corporate Yield Curve Methodology, 2019) | Needs trade or quote counts, which are not in the data |
| Line on both moneyness and duration | Not used: three parameters on five points |
| Issuer curve from non-callable FHLB bonds | Closer to BVAL; no bullet prices in the data |

#### vii. Assumptions and Limitations

- **The inputs are not independent.** All five prices are BVAL evaluations, and BVAL may itself price these bonds from a line of OAS. A close fit shows consistency with BVAL, not that the market trades there. No trades have been checked.
- The result says the target bond is priced richer than these five bonds imply. It does not show that 99.38 is wrong: a direct quote or trade on the bond, or its larger size (USD 106.5 million against 45–85), could explain the gap.
- Five bonds on one date do not support statistical inference, and no confidence interval is given.
- Part of the slope may come from the model. No volatility skew is included, and the slope moves from −0.08 to −0.16 when $\sigma$ goes from × 0.8 to × 1.2.
- The target lies inside the range of the comparables' moneyness, but only one of them (5.22%) is above it.
- The average gap starts on 11/2 because the closest comparable fell by 0.43 between 10/30 and 11/2 while the target rose by 0.06; the cause is unknown. On 11/23 the gap was −0.001 against an average of −0.062, but values near zero also occurred on 11/5 and 11/6.

#### viii. Testing

| Test | Result | Test name |
|---|---|---|
| `fit_line` agrees with `numpy.polyfit` on the project data | To $10^{-10}$ relative | `test_fit_line_matches_numpy_polyfit` |
| Exact line recovered; residuals orthogonal to $1$ and $x$ | To $10^{-12}$ | `test_fit_line_exact_and_residuals_orthogonal` |
| Too few points, equal $x$ and unequal lengths rejected | Raises | `test_fit_line_rejects_bad_input` |
| Price history equals the valuation-date prices of all six bonds | Exact | `test_history_agrees_with_valuation_date_prices` |
| Terms and cash flows of the two added bonds | Exact | `test_extended_peers_terms` |
| The target's own OAS does not affect its estimate | Exact | `test_target_price_is_not_an_input` |
| Stored results agree with `relative_value.csv` and with each other | To $10^{-3}$ | `test_stored_results_are_consistent` |
| Leave-one-out price errors (moneyness) are inside half the bid–ask spread | Largest 0.029 against 0.080–0.118 | `test_leave_one_out_errors_within_half_bid_ask` |
| Estimate moves by less than 0.03 for $\sigma$ ± 20% | 0.022 | `test_estimate_barely_depends_on_sigma` |
| 99.25 lies on the line; 99.00 lies above all comparables | Holds | `test_challenge_quotes_fall_on_both_sides_of_the_peers` |

With duration on the axis, one leave-one-out error (4½ 08/27/29, 0.118) exceeds half the bid–ask spread (0.109).

### Checks of the price from comparables

#### i. Purpose

Test the price of FHLB 5 09/28/29 from comparable bonds beyond one date and one set of assumptions: number of bonds, axis, valuation error, the cause of the 0.12 gap to BVAL, and the order of the bonds.

#### ii. Overview

`scripts/checks/comparables_checks.py` repeats the line fit on each of 16 dates (`history`), under 19 other assumptions (`assumptions`) and with every set of 3, 4 or 5 comparables (`subsets`).

#### iii. Data

BVAL history of six bonds, 10/30 to 11/23/2026; Treasury par yields; curve, $a$ and $\sigma$ of 11/23. There is no SOFR curve or swaption quote for the earlier dates.

#### iv. Specification

- Curve of an earlier date = SOFR curve of 11/23 with zero rates moved back by the change of the Treasury yields since then. Swap spreads, $a$, $\sigma$ and time to maturity stay at 11/23. The error this causes is common to the six bonds, so levels of OAS on those dates are not reliable, but distances to the line are usable.
- Richness = market mid − price at the OAS on the line.
- Leave-one-out as in the previous section, on every date and both axes: 80 errors per axis.
- Outputs `results/comparables_history.csv`, `comparables_loo_history.csv`, `comparables_assumptions.csv`, `comparables_subsets.csv`.

| Date | Richness, line on moneyness | Largest residual (bp) | Leave-one-out error, root mean square: moneyness / duration |
|---|---|---|---|
| 10/30 | −0.33 | 8.8 | 0.18 / 0.22 |
| 11/2 | 0.01 | 10.9 | 0.16 / 0.21 |
| 11/5 | 0.11 | 4.8 | 0.06 / 0.11 |
| 11/10 | 0.00 | 2.8 | 0.04 / 0.10 |
| 11/16 | 0.05 | 1.9 | 0.03 / 0.12 |
| 11/18 | 0.07 | 4.6 | 0.06 / 0.14 |
| 11/20 | 0.02 | 0.7 | 0.01 / 0.05 |
| **11/23** | **0.12** | **0.8** | **0.02 / 0.07** |

| Assumption on 11/23 | Richness (bp of OAS) | Order of the six bonds |
|---|---|---|
| Production | 7.4 | 5 09/29 < 5.22 < 5 06/29 < 4½ < 4.223 < 4 |
| $\sigma$ × 0.8 / × 1.2 | 6.5 / 8.2 | Unchanged |
| $a$ = 0.03 / 0.10; skew −1.6 to +8.1 bp; 3PM curve | 7.4 to 7.6 | Unchanged |
| Treasury benchmark | 8.3 | Unchanged |
| Nine call rules (10 to 50% missed calls, refinancing cost, cancellable swap) | 6.9 to 8.1 | Unchanged |

#### v. Rationale

- **Moneyness is better than duration on all 16 dates.** The axis had been chosen after seeing the data of 11/23; the other 15 dates were not used in that choice. The likely reason: in this model the OAS falls with moneyness, and the duration of a callable is itself a function of moneyness and of the bond's own price.
- **The number of bonds matters less than having bonds on both sides.** The 11 sets with a comparable above and below the target's moneyness give 99.25 to 99.26. The five sets without the 5.22% bond, the only comparable above the target, give 99.22 to 99.26.
- **The method follows practice.** BVAL prices a bond without enough direct observations from comparable bonds (Section 3) and shows a line of OAS for an agency callable (Figure 4). PCAOB AS 2501 (paragraphs .A5–.A6) asks how similar instruments were identified and why they are comparable.
- **The 0.12 gap appeared on the valuation date.** The average gap from 11/2 to 11/20 is 0.04 and on 11/20 it was 0.02. On 11/23 the target rose by 0.04 while all five comparables fell by 0.05 to 0.13. The half bid–ask spread of the target also widened, from 0.083 to 0.108. A new quote or trade used only for this bond would look like this, but so would other changes inside BVAL.
- **With the average gap of 0.04 the estimate would be 99.30** instead of 99.26. Both are inside the published range of 99.22 to 99.32.

#### vi. Alternatives

| Alternative | Status |
|---|---|
| Duration on the axis (BVAL) | Reported beside moneyness; worse on every date |
| Average of several dates instead of one | Not used for the main estimate: the earlier curves are approximations |
| Other causes of the gap: volatility, skew, call behaviour, curve time, benchmark | Tested: none brings the gap below 6.5 bp |
| Issue size (USD 106.5 million against 45–85) | Cannot be tested with one larger bond. The gap was near zero on several dates with the same sizes, so size alone does not explain 0.12 |

#### vii. Assumptions and Limitations

- **The fit of 11/23 is better than usual.** Leave-one-out errors are inside half the bid–ask spread for all five bonds on 11/23, but for 70 of 80 across all dates; eight of the ten failures are before 11/4.
- **0.12 is not proof that the bond is mispriced.** It is above every leave-one-out error of 11/23 (0.03), but errors above 0.09 occurred on seven of the 16 dates.
- All inputs are BVAL prices. The market may trade elsewhere: in a study of U.S. corporate bonds, only 58.59% of Markit valuations lay inside the Bloomberg bid–ask range (Jankowitsch, Nashikkar and Subrahmanyam, p. 24). That study covers corporate bonds in 2004–2006, not agency bonds.
- Confirming the cause needs the BVAL score and the trades of the bond on 11/20 and 11/23 (terminal, screenshot list items 6.1 and 6.2).

#### viii. Testing

| Test | Result | Test name |
|---|---|---|
| Line, slope and residual vs `numpy.polyfit` | $10^{-12}$ relative | `test_line_matches_numpy_polyfit` |
| 11/23 in the history equals the production estimate | 0.03 bp; 0.001 per 100 | `test_valuation_date_agrees_with_the_production_line` |
| Moneyness has the smaller leave-one-out error on all 16 dates | Holds | `test_moneyness_beats_duration_on_every_date` |
| Richness is largest on 11/23 and below 0.02 on 11/20 | Holds | `test_richness_is_largest_on_the_valuation_date` |
| Order of the six bonds and richness of 6.5 to 8.5 bp in 20 cases | Holds | `test_target_is_the_richest_under_every_assumption` |
| Sets that bracket the target agree | Within 0.015 | `test_subsets_that_bracket_the_target_agree` |

## Part IV. Mortgage Pass-Through OAS

### Monte Carlo OAS of a pool against the TBA

#### i. Purpose

Answer one question on 2026-11-23: how much more than the FNCL 6.5 TBA should pool CB8012 cost, and is any gap to the market price real value or payment for prepayment risk? CB8012 is a Fannie Mae 30-year 6.5% pool of low-balance loans (\$150–200 thousand). Small loans refinance less, so the pool trades above the TBA. The difference is the pay-up.

#### ii. Overview

1. Calibrate one-factor Hull-White to 16 at-the-money swaptions that matter for mortgages.
2. Simulate monthly rate paths and turn the 10-year swap rate into a mortgage rate on each path.
3. Turn the mortgage rate into prepayments and prepayments into cash flows, for the TBA collateral and for the pool.
4. Solve the TBA's OAS from its price. Price the pool at that OAS: this gives the pay-up. Solve the pool's own OAS from its price: the difference is the OAS gap.

**Result.** The model pay-up is 47.7/32 and the OAS gap +0.4 bp. Reasonable prepayment assumptions move the pay-up by −11 to +11/32 and change the sign of the gap to the market. **The conclusion is therefore: cannot tell.**

#### iii. Data

| Input | Source | In the repository |
|---|---|---|
| SOFR curve, swaption volatilities | Parts I and II | Yes |
| TBA and pool prices, TBA collateral assumption, mortgage rate | Bloomberg (OAS1, BVAL) | No, `private/mbs/inputs.yaml` |
| Pool characteristics | Fannie Mae PoolTalk | No |
| Past mortgage rates | FRED, MORTGAGE30US; weeks up to the trade date only | No |
| Prepayment history | Freddie Mac Single-Family Loan-Level Dataset, sample files, 30-year fixed, 2018–2026 originations, months up to 2025-09 | No; the estimated parameters are in `data/processed/prepayment_parameters.json` |

The licensed inputs stay on the author's computer. The files in `results/` hold model outputs only. The comparison with market prices and with Bloomberg's OAS1 is written to `private/mbs/results/`.

#### iv. Specification

**Calibration.** One $a$ and one $\sigma$, least squares on normal volatilities, tenors 2Y and 10Y, expiries 6M, 1Y, 2Y, 3Y, 4Y, 5Y, 7Y, 10Y: $a = 0.0391$, $\sigma = 117.2$ bp. The callable-bond parameters are not used here.

**Rate paths.** With $x_t = r_t - f(0,t) = g_t + \tfrac{1}{2}\sigma^2 B(t)^2$ and $B(t) = (1 - e^{-at})/a$,

$$
\begin{aligned}
dg &= -a\,g\,dt + \sigma\,dW, \qquad I_t = \int_0^t g_u\,du \\
D_t &= P(0,t)\,\exp\!\left(-I_t - \tfrac{1}{2}\operatorname{Var}(I_t)\right)
\end{aligned}
$$

$(g, I)$ is drawn from its exact joint normal distribution at the payment dates, so the step size causes no error there. Scrambled Sobol points are mapped to increments by a Brownian bridge: 10 independent scramblings of 1,024 paths.

**Mortgage rate.** $M_t = M_0 + (S^{10Y}_t - S^{10Y}_0)$ with $M_0$ the mortgage rate observed on the trade date. This equals the 10-year swap rate plus today's spread.

**Prepayment.** For incentive $x$ = note rate − mortgage rate one month earlier:

$$
\begin{aligned}
\text{turnover} &= k_T\,T_0\,s_{size}\,\text{season}(m)\,\min(1, age/\rho_T)\,e^{\beta \min(x,0)} \\
\text{refinancing} &= \frac{k_R\,R_{max}\,q_{size}}{1 + e^{-(x - x_0)/w}}\,\min(1, age/\rho_R)\,e^{-\theta b} \\
SMM &= 1 - (1 - \text{turnover})(1 - \text{refinancing})
\end{aligned}
$$

$b$ is the average of $\max(x,0)$ over the previous 24 months (burnout); $\theta = 0$ in the base case. The shape is estimated by maximum likelihood on all months up to 2025-09. The two multipliers $k_T = 0.94$ and $k_R = 0.60$ are estimated on the last 12 of those months. A loan of \$150–200 thousand has 0.37 times the refinancing and 1.42 times the turnover of a loan of \$400–550 thousand.

**Cash flows.** One average loan per pool; level payment at the WAC; the investor receives the coupon and all principal. Settlement 2026-12-10, 9 days of accrued interest (30/360), first payment 2027-01-25, actual delay 24 days.

**Price and OAS.**

$$
\text{clean price} = \frac{100}{P(0,t_s)}\,\mathbb{E}\Big[\sum_k C_k\,D_{t_k}\,e^{-s\,(t_k - t_s)}\Big] - \text{accrued}
$$

Brent's method solves for the spread $s$. Both securities use the same paths.

**Risk.** All par OIS quotes ±25 bp and a new bootstrap, at a fixed OAS, with the same random numbers. Convexity is divided by 100, as on Bloomberg. Key rates 6M, 2Y, 5Y, 10Y, 20Y, 30Y. The scenario table is a full revaluation.

**When a conclusion is allowed (set before the results).** Two standard errors at most 1/32 on the pay-up, 1 bp on the OAS and 0.05 years on the duration. The gap to the market must keep its sign and exceed 2/32 for every assumption and in two joint cases. Otherwise the answer is "cannot tell".

#### v. Rationale

- **Monte Carlo:** prepayments depend on past rates (lag, burnout), so a backward solver on the current rate is not enough.
- **One factor:** it shares closed forms with Part II. Bloomberg's index methodology (2026, p. 81) and LSEG's index guide (2026, p. 40) use Libor-market-type models for US securitized or mortgage bonds. A separate five-factor, shifted-lognormal market model fitted to the same swaptions changed the pay-up by −0.9 to +0.8/32, and by −2.5 to +1.1/32 when the 2Y–10Y correlation runs from 0.81 to 0.90. That model is not in the repository, because its correlation and volatility functions have no source yet.
- **2Y and 10Y swaptions:** Stein et al. (2010, p. 16) and Levin (2004, p. 77) use these tenors, the main mortgage hedges. No public source of the last five years names the same cells.
- **10Y swap plus a constant spread:** LSEG Yield Book (2025), New York Fed Staff Report 674 (2018, p. 28, note 38) and CBO (2014, p. 29) use this form.
- **Turnover plus a refinancing S-curve:** Berger et al. (2024) and the Federal Reserve's note on its MBS model (2024) use this structure.
- **Long-run shape, recent level:** Parrent (2023, p. 15) and RiskSpan (2022) describe this practice. The 12-month window is our own choice.
- **25 bp moves of the par curve at a fixed OAS:** Bloomberg (2026, pp. 103–104) and LSEG (2026, pp. 131–132).
- **Sobol with a Brownian bridge:** the default of LSEG's Open Source Risk Engine. No public source describes the sampling of a current MBS model.

#### vi. Alternatives

| Alternative | Result | Decision |
|---|---|---|
| Antithetic paths with a control variate, 10,000 paths | Misses the accuracy target for the TBA OAS | Not used |
| Refinancing lag of 2 or 3 months | Worse likelihood by 498 and 2,095; the first gap is not statistically clear. Pay-up −1.1 and −3.5/32 | 1 month, others in the range |
| Burnout strength above zero | None of the forms tried improved the forecast of 2025-10 to 2026-06 | Scenarios 0.2, 0.4, 0.8 |
| Two borrower groups, fast and slow | No better forecast (error 4.98 against 4.93 without) | Not used |
| Several loans per pool, grouped by note-rate quartile | Pay-up −0.5 to −0.7/32 | One average loan |
| Two prepayment multipliers fitted to eight TBA prices | Failed all three tests written beforehand: OAS error 7.9 bp (limit 5), multiplier 3.11 (limit 3), out-of-sample price error 6.6/32 (limit 4) | Not used for conclusions |

#### vii. Assumptions and Limitations

![Change in the pay-up by assumption](../figures/mbs_pay_up_sensitivity.png)

| Assumption | Pay-up change, 1/32 |
|---|---|
| Speed level: any 12 months from 2018-10 to 2025-09 | −11.4 to +10.8 |
| Burnout 0.2 to 0.8 | −4.1 to +4.6 |
| Low-balance refinancing 0.38 to 0.33 of a TBA loan (stress 0.23) | −0.9 to +6.8 (+25.5) |
| Low-balance turnover equal to a TBA loan | +5.9 |
| TBA loans above \$550 thousand | +4.2 |
| Refinancing lag 2 to 3 months | −1.1 to −3.5 |
| Mortgage-rate formula (stress 0.7 × 10Y) | −3.0 to +3.5 (−6.8) |
| Swaptions used | −0.1 to +1.4 |
| Joint cases | −8.1 and +49.5 |

- **The speed level is provisional.** The multipliers will be set again from dealer forecasts of 2026-11-23. One paper (Staff Report 674) does this directly. The multipliers used now failed part of their own test: average speeds of 2025Q4 and 2026Q1 are still 6.4 and 5.5 points too low.
- **The range is too narrow on the slow side.** Actual speeds of the 6.0–7.0% coupons in 2026Q3 averaged 18.95 CPR, below the lowest value the historical range allows (21.53).
- **Loan-size classes are coarse.** One set of multipliers covers all loans of \$150–200 thousand, and the loans of CB8012 lie towards the lower end of that class. Eleven classes re-estimated on the same Freddie Mac loans, with the other shape parameters fixed, raise the pay-up by about 4/32 when only the pool changes, and by 6/32 when the TBA collateral moves to a smooth curve as well. This is above the 2/32 limit but inside the range of the speed level, so the conclusion does not change. The curve is our own choice (monotone interpolation in the logarithm of the loan size). This is a one-off calculation outside the repository and is not in the table above; the production classes will be reviewed when the speed level is set again.
- **Changes do not add up.** The low joint case (−8.1) is smaller in size than the largest single change (−11.4), because the effects interact. The joint cases are not bounds and carry no probability.
- **OAS gap is not cheapness.** It also contains payment for prepayment risk, liquidity and model error. This project cannot separate them.
- **Constant $\sigma$, at-the-money volatilities only.** A time-dependent $\sigma$ changes the pay-up by 0.1 to 0.2/32. Skew is estimated at −0.1 to +1.0/32, from other dates.
- **Settlement of the pool price is unconfirmed.** If it is two weeks earlier than assumed, the gap to the market is about 3/32 larger.
- **One pool on one date.**

#### viii. Testing

| Check | Measured | Where |
|---|---|---|
| Simulated discount factors against the curve | Within 0.0001 at 5, 10 and 29 years | `results/mbs_rate_checks.csv` |
| Simulated 10-year payer swaptions against the closed form | Within 0.2 bp of notional | `results/mbs_rate_checks.csv`, `test_simulated_swaption_matches_jamshidian` |
| Two standard errors with 10 × 1,024 paths | Pay-up 0.27/32, OAS gap 0.17 bp, TBA OAS 0.27 bp | `results/mbs_convergence.csv` |
| No prepayment: principal and interest form a level payment | Relative error below $10^{-9}$ | `test_cash_flows_without_prepayment_are_an_annuity` |
| No volatility, no prepayment: OAS equals the static spread | $10^{-8}$ | `test_oas_without_volatility_and_prepayment_is_the_static_spread` |
| Same collateral on both sides | Pay-up and OAS gap are zero | `test_identical_collateral_has_no_pay_up` |
| Base case | 47.7/32 and +0.4 bp, the same as the one-off script used while the methods were chosen | `test_base_case_regression` (needs the licensed inputs) |

**Out-of-sample test of the speeds.** The parameters use data up to 2025-09. FHFA's report for 2026Q3 was opened once, after they were fixed. The mortgage rates of the quarter are the actual ones.

| Coupon | Actual CPR | Model | Speed of the previous quarter |
|---|---|---|---|
| 6.0% | 12.3 | 15.7 | 18.7 |
| 6.5% | 19.2 | 25.8 | 27.7 |
| 7.0% | 25.4 | 34.2 | 33.0 |
| Root mean square error | | 6.7 | 7.6 |

The model is about a third too fast (25.2 against 18.95 on average). It is only slightly better than repeating the previous quarter, a comparison added after the result was known. This is one quarter and three coupons, run as a one-off calculation outside the repository. It is the reason why the speed level is reported as a range.

---

## Change log

| Date | Component | Change | Reason |
|---|---|---|---|
| 2026-12-30 | IV Agency MBS | New limitation: loan-size classes. Finer classes raise the pay-up by about 4/32. No code or number changes | The pool lies near a class boundary, so the class limits are a material assumption |
| 2026-12-30 | IV Agency MBS | The FHFA 2026Q3 comparison is reported as the out-of-sample test of the speeds. The plan to wait for 2026Q4 is dropped. No code or number changes | 2026Q4 will not be published before 2027; 2026Q3 was unseen when it was used |
| 2026-12-30 | IV Agency MBS | New package `src/hwoas/mbs/`, `scripts/run_mbs.py`, `scripts/checks/mbs_checks.py`, `scripts/checks/estimate_prepayment.py`, `tests/test_mbs.py` (12 tests), `run_all.py --mbs`, section `mbs` in `config.yaml`, results `mbs_*.csv` (six) and `data/processed/prepayment_parameters.json`. Part IV written. No callable-bond code or result changes | Second product of the project: path-dependent cash flows need Monte Carlo and a prepayment model |
| 2026-12-28 | Code style | `scripts/run_callable.py` split into one function per table and figure; type annotations for all of `src/hwoas/`, checked for presence by ruff; interfaces for a curve (`curve/base.py`), a curve instrument and a calibration model; `end_date` and `convexity` are declared fields of the instruments. No value changes | Easier to read; nothing is attached to an object after it is created |
| 2026-12-28 | III Pricing tool | New `scripts/price_bond.py` and `tests/test_price_bond.py` (2 tests): spread, risk, swap hedge and value against the comparables for any clean price of FHLB 5 09/28/29. It uses the existing functions and definitions. Limited to this bond: for any other bond, the line of comparables would include FHLB 5 09/28/29, which is rich and pulls the line down | One command from a quote to what it means |
| 2026-12-28 | III PDE | The tridiagonal system of each time step is solved by `scipy.linalg.solve_banded` instead of `numerics.linalg.solve_tridiagonal`, which stays in use for the spline and as a test of the PDE. No result changes; the times in `results/pde_method_comparison.csv` are new | One OAS takes about 1.4 instead of 4 seconds |
| 2026-12-28 | Trade date | The trade date is read from `config.yaml` only (`hwoas.config.TRADE_DATE`); data file names, the settlement date, the 3Y cutoff knot and the end of the FOMC knots follow from it. `curve.cutoff_years` in `config.yaml` now also sets the cutoff of the pricing curve. `SETTLE` renamed `TRADE_DATE`. No value changes. Another date also needs its own data files, and the list of short-end quotes (one per FOMC segment) and the futures contracts must be chosen again | The date was written in four modules and in the data file names |
| 2026-12-28 | III PDE | `pde.solve` split into one time step (`_ThetaScheme`), one event (`_apply_event`) and the backward loop. New options `Grid.theta` and `Grid.exact_forward` and the argument `observe` replace the second copy of the solver in `scripts/make_figures.py`. 2 tests added. Prices are bit-for-bit the same as before in 34 combinations of settings | One solver for production, checks and figures |
| 2026-12-28 | III Risk | New `src/hwoas/pricing/risk.py` and `tests/test_risk.py` (4 tests). It replaces six copies of the duration formula and two of the par swaps in `scripts/`. `BumpedCurve` and the key tenors moved there from `src/hwoas/study.py`. Definitions and shift sizes are unchanged; no result changes | One place for the risk definitions |
| 2026-12-28 | Opening tables | New table of numerical methods with their files and checks. "Largest limitation" is now "Main limitation" and states the effect on the OAS where measured. No code or number changes | The code of the general numerical tools was not referenced; the limitations had not been ranked |
| 2026-12-28 | Repository | Checks moved to `scripts/checks/`; paths, dates and the calibrated model shared by the scripts moved to `src/hwoas/study.py`; new `run_all.py`; `slow` and `bloomberg` test markers; ruff in CI. Terminal screenshots, old web pages, their images and three slide figures removed. Overview now marks the tree, Monte Carlo and Part IV as not implemented. Entries below keep the file paths of their date. No production number changes | One command to rebuild and check the results; no duplicated set-up code; no outdated numbers in the repository |
| 2026-12-26 | III Sources (call decision, OAS, root finding, duration) | Added Kalotay, Williams and Fabozzi (1993, pp. 37–46 read, pp. 35–36 in part), Brent (1971, abstract) and Sarkar and Hong (2004, abstract). New limitation: the refinancing-cost rule leaves out the cost of refinancing at maturity. No code or number changes | These sources were open items; the first supports the lower-bound statement, the call rule and the OAS and duration formulas |
| 2026-12-26 | III Duration, hedge, pricing from comparables | New sections "Duration and hedge checks" and "Checks of the price from comparables". New `scripts/hedge_checks.py`, `scripts/comparables_checks.py`, `tests/test_hedge_checks.py`, `tests/test_comparables_checks.py` and results `duration_*.csv` (two), `hedge_*.csv` (four), `comparables_*.csv` (four). No production number changes | The duration and the hedge had never been compared with real price or curve changes, and the line on moneyness rested on one date. Findings: model duration explains daily price changes (slope 0.93 ± 0.15), the duration without the call does not (0.53 ± 0.10); three swaps leave 0.1% of the daily risk; moneyness beats duration on all 16 dates; the 0.12 gap to BVAL appeared on 11/23 and is not caused by the assumptions tested |
| 2026-12-26 | III OAS (new section, root finding, Z-spread); II vii | New section "OAS definition, benchmark and spread decomposition". `solve_z_spread` discounts the cash flows directly instead of solving the PDE without the call; the PDE route is now a test. New `scripts/oas_checks.py`, `tests/test_oas_checks.py`, data `oas1_s490_3pm_2026-11-23.csv` and results `oas_definition.csv`, `oas_monotonicity.csv`, `oas_benchmark.csv`, `curve_timing.csv`, `oas_timing.csv`, `oas_uncertainty.csv`. Root finding gains a proof that the OAS is unique. No production number changes | The definition, compounding and benchmark were not documented, and the Z-spread does not need a model. The gap between OAS1 and ICVS rates is now traced to the time of the quotes, not to a convention: on the 3PM curve the OAS is 3.1 bp higher. Correction: the FixedIncome notes do not state the OAS equation, as this document said before |
| 2026-12-26 | III PDE, call decision; II (one row, one source) | New sections "Crank-Nicolson PDE solver" and "Other call rules". New `scripts/pde_checks.py`, `tests/test_pde_checks.py` and results `pde_boundary.csv`, `pde_jump_nodes.csv`, `pde_kink_repairs.csv`, `pde_method_comparison.csv`, `notice_calibration.csv`, `call_behaviour.csv`. `pde.solve` gains the optional argument `edges`, used by checks only. No production number changes | The PDE section was missing. The reason for using a PDE is corrected: quadrature is faster and more accurate for this bond. Cell averaging and the Rannacher steps are now tested separately: averaging alone is enough on this bond. The notice-date effect was a one-off calculation at $a$ = 0.03 and is now reproducible. The assumption of optimal calls now has sources and a range: +0.0 to +1.0 bp for a swap-driven rule or refinancing costs, +8.5 bp if half of the optimal calls are missed |
| 2026-12-25 | II Calibration (alternatives) | New `model/gaussian.py`, `pricing/quadrature.py`, `scripts/calibration_alternatives.py`, `tests/test_gaussian.py`; results `calibration_alternatives.csv`, `sigma_t.csv`, `quadrature_check.csv`. Existing code and results unchanged | The $\sigma(t)$ and two-factor checks were one-off calculations and could not be reproduced from the repository. Redone at $a$ = 0.0854: −0.18 and −0.43 bp on the OAS. The new pricer also confirms the PDE to 0.001 bp |
| 2026-12-25 | II Calibration ($a$) | $a$ is estimated from 12 VCUB swaptions (9M–3Y × 1Y–3Y, one $\sigma$ per expiry) instead of fixed at 0.03: new `calibrate_mean_reversion`, `vcub_swaptions` and `calibrate` in `model/calibration.py`; all scripts take $a$ and $\sigma$ from `calibrate`. New `scripts/mean_reversion.py` and results `mean_reversion.csv`, `mean_reversion_fit.csv`, `vol_level.csv`. The $a$ range in the error budget is now 0.03 to 0.10 (was 0.01 to 0.05). Part II written. All Part III results and figures recomputed | $a$ = 0.03 did not fit the swaptions that surround this bond (RMSE 2.48 bp against 0.43). $a$ 0.03 → 0.0854, $\sigma$ 121.76 → 131.46 bp. At mid: OAS 23.44 → 22.67 bp, option cost 45.82 → 46.60, effective duration 1.667 → 1.662. Price from comparables 99.253 → 99.256; the deep-dive bond keeps the lowest OAS in every case |
| 2026-12-25 | 1.2, 1.3 (sources) | Global solution now rests on Hagan and West (2006, pp. 92–93), and the 3Y cutoff on the FixedIncome2025 notes (5.3) and Heitfield and Park (2019). Finastra (2020) and Andersen and Piterbarg (2010) removed; no numbers change | Sources limited to papers, central banks, official documents and the course notes that were read in the original. Finastra is a vendor white paper; the book was not read |
| 2026-12-25 | 1.2 Bootstrap (short end) | `formal_inputs` now uses 8 OIS quotes (2W, 2M, 4M, 5M, 6M, 8M, 10M, 1Y) on the 8 FOMC segments, with no constraints. The previous curve (4 SR3 futures at settlement, three assumptions) is kept as `futures_inputs`. New `held_out_swaps`, `scripts/compare_short_end.py`, `results/short_end_*.csv`; tests updated. All Part III results and figures recomputed | The futures settle at 15:00 New York time and do not match the swap quotes; this created a 13 bp step on 9/16/2027. At mid: OAS 23.70 → 23.44 bp, option cost 45.59 → 45.82, effective duration 1.672 → 1.667. Price from comparables stays at 99.25 and the deep-dive bond keeps the lowest OAS in every case |
| 2026-12-25 | 1.2, 1.3 | Statement that Bloomberg's OAS is quoted against S490 removed; effect of the spline cutoff on forwards and OAS added | Bloomberg's index methodology measures OAS against the Treasury curve; the cutoff check was open |
| 2026-12-25 | III Pricing from comparables | New `scripts/pricing_analysis.py`, `numerics/regression.py` (`fit_line`), `tests/test_pricing_analysis.py`; data `fhlb_peers_extended_2026-11-23.csv` and `fhlb_bval_history_2026-10-30_2026-11-23.csv`; results `pricing_*.csv`. Existing code and results are unchanged | Value the bond from comparables, as an evaluated-pricing desk does, instead of only solving its OAS from a given price. Model-implied price 99.25 (range 99.22–99.32) against the BVAL mid of 99.38 |
| 2026-12-25 | III Investor analysis | New `scripts/investor_analysis.py` and results `ranking_robustness.csv`, `switch_analysis.csv`, `relative_value.csv`, `hedge_deep_dive.csv`, `hedged_pnl.csv`, `swaption_sigma.csv`; `CallableBond.call_threshold` (0 by default, prices unchanged); `tests/test_investor_analysis.py` | Review feedback: test whether the ranking survives other issuer behaviour and volatility, state richness in price, and give a concrete hedge. The deep-dive bond has the lowest mid OAS in all five cases; new money gets 6–15 bp more in the peers, but switching out pays only for the 4½% bond (+2 bp) |
| 2026-12-25 | III Call decision | The call is decided on the notice date, 5 business days before each call date (`CallableBond.notice_days`, `pde.issuer_call_notice`, `dates.subtract_business_days`); `call_notice_business_days` added to both FHLB data files; `bond_events` now takes the model and the spread. `results/call_boundary.csv` is on notice dates and also gives the boundary without the OAS. All Part III results and figures recomputed | The terms require at least 5 business days' notice. At mid: OAS 23.24 → 23.70 bp, option cost 46.05 → 45.59 bp, effective duration 1.670 → 1.672. Peers' OAS rise by 0.37–0.47 bp and the deep-dive bond stays the lowest of the four |
| 2026-12-25 | 1.2 Bootstrap | Section ii: constant expected overnight rate between FOMC effective days is stated as an assumption | The earlier wording said the rate can only change with the FOMC; no numbers change |
| 2026-12-19 | III OAS root finding | Removed `illinois` from `numerics/roots.py`. `test_oas_brent_agrees_with_illinois` replaced by `test_oas_brent_agrees_with_brentq` (`scipy.optimize.brentq` on the same coarse-grid OAS problem); the Illinois checks in `test_hull_white.py::test_root_finders` removed | Illinois was no longer used by production code; keep `roots.py` to the solvers in use (Newton for Jamshidian, Brent for OAS, Z-spread and yields). The library benchmark follows the project rule for test baselines |
| 2026-12-18 | III PDE (diagnostics, figure) | `scripts/make_figures.py order` draws `figures/pde_convergence_order.png`: observed order $p = \log_2$(ratio of successive errors) per grid halving for the five variants (option and callable), read from `results/pde_convergence_ablation.csv`; cell colour $|p - 2|$. Replaces the log-log line plot on the convergence slide; no numbers change | Easier to read than ten lines on two log-log panels: the final scheme gives $p$ = 1.93–2.02 (option) and 1.99–2.02 (callable); with one fix or none $p$ ranges from −2.2 to 8.8; implicit Euler tends to 1 |
| 2026-12-18 | III Duration (convention vs model) | New `pricing/conventions.py` (street-convention yield to maturity / call / worst and modified duration); `scripts/duration_comparison.py` writes `results/duration_comparison.csv` and `figures/duration_comparison.png`; `tests/test_conventions.py` | Replace the price-vs-shift figure on the risk slide with evidence of what the model adds: today yield-to-worst duration is 2.60 (maturity) vs model effective 1.67; yield to worst jumps to 0.81 when the clean price crosses par (about −40 bp), the model moves smoothly |
| 2026-12-18 | III Peer relative value | New `data/raw/bloomberg/fhlb_peers_2026-11-23.csv` (3 FHLB callables, screenshots 31–33, 40–45), `load_peers` and `semiannual_dates` in `pricing/bonds.py`; `CallableBond.cashflows` now computes each coupon by 30/360 accrual (supports a short final coupon; deep-dive cash flows unchanged); `scripts/peer_oas.py` writes `results/peer_oas.csv` and `figures/peer_spreads.png`; `tests/test_peers.py` | Put the OAS in context. At mid, OAS 23.2 bp vs 28.2 (5.22 08/29/29), 30.3 (5 06/29/29), 37.5 (4½ 08/27/29); option cost 46.0 vs 51.6, 40.8, 26.3. Common $\sigma$ = 121.75 bp |
| 2026-12-18 | III OAS (spread decomposition) | New `solve_z_spread` in `pricing/callable_bond.py` (bond without the call, same PDE, Brent); `run_callable.py` adds `z_spread_bp` and `option_cost_bp` to `results/oas_deep_dive.csv`; `make_figures.py spread` draws `figures/spread_decomposition.png` | Show what the OAS means for an investor: at mid, Z-spread 69.3 bp = OAS 23.2 bp + option cost 46.0 bp (bid 73.3 = 29.6 + 43.7; ask 65.3 = 16.8 + 48.5). Checked: option value 1.24 / bullet duration 2.67 ≈ 46 bp. The Z-spread does not depend on σ, so a change in σ moves the option cost and the OAS one-for-one in opposite directions |
| 2026-12-18 | III OAS root finding | `solve_oas` and `scripts/oas_error_budget.py` use a project-written Brent's method (`roots.brent`, $x_{tol} = 10^{-12}$ in $s$ = $10^{-8}$ bp) instead of Illinois; Illinois kept in `roots.py` and as a test benchmark, `scipy.optimize.brentq` as a test benchmark. Error budget root tolerance is now $x_{tol}$ ($10^{-8}$ bp) instead of $10^{-9}/|\partial P/\partial s|$ ($6 \times 10^{-8}$ bp); figure x-axis starts at $10^{-9}$ | Brent is the industry-standard bracketing solver (QuantLib `CallableBond::OAS`, SciPy `brentq`). OAS unchanged: 23.2374321716 bp (Brent) vs 23.2374321745 bp (Illinois), difference $3 \times 10^{-9}$ bp; both take 9 PDE solves |
| 2026-12-18 | III PDE (diagnostics) | `scripts/make_figures.py`: the ablation is now 2×2 (smoothing = Rannacher damping steps + cell averaging, on/off × exact step average of $f(0,t)$, on/off) plus implicit Euler ($\theta = 1$), grids $m = 50$–$1600$, and a callable-bond panel (successive-grid differences). `pde_variant` gains a `theta` argument. The production solver is unchanged | Show which ingredient gives clean order 2. Only both fixes do: ratios 3.81–4.06 (option) and 3.97–4.06 (callable); with one fix or none they range 0.2–440; implicit Euler 1.48, 1.70, 1.89 (first order). A check without cell averaging (Rannacher + exact $f$ only) was also erratic, so the scheme is the simplest one that converges cleanly |
| 2026-12-18 | III OAS (error budget) | New `scripts/oas_error_budget.py`: OAS re-solved on grids $m = 100$–$1600$ ($\Delta t$ halved with $\Delta x$); domain truncation $n_{sd} = 3$–$9$ at fixed $\Delta x$; Newton history of the curve bootstrap. Outputs `results/oas_grid_convergence.csv`, `oas_error_budget.csv`, `numerical_checks.csv`, `figures/oas_error_budget.png` | Grid error in the OAS at the production grid is 0.023 bp (Richardson; price error / $|\partial P/\partial s|$ gives the same); truncation ±6 → ±9 sd changes it by under $10^{-9}$ bp; root tolerance $6 \times 10^{-8}$ bp. Model and market ranges are 0.3–12 bp, so they dominate. Newton: $e_{k+1}/e_k^2$ = 12, 44, 52 (quadratic) |
| 2026-12-17 | 1.1, 1.3 | Section 1.1 now describes the SOFR data. Section 1.3 numbers recomputed on the SOFR curve (25 knots, 50Y end), replacing the provisional Treasury figures; comparisons now run to 50Y instead of 30Y; spline LU check added for the SOFR knots. The "knots are not FOMC dates" limitation is removed | Main curve is now SOFR (Section 1.2). Variant C still chosen: no jump at 3Y, flat forward at 50Y |
| 2026-12-17 | 1.2 Bootstrap | Main curve switched from Treasury par yields to the SOFR OIS curve (Bloomberg S490: SOFR fixings, 4 SR3 futures, OIS 1Y–50Y). Short-end knots on FOMC effective days; first segment fixed at the latest SOFR; equal-step assumption for the Mar27 and Jun27 contracts (notes Ch. 12). All equations solved together by Newton's method with an analytic Jacobian and LU with partial pivoting. The 11M swap is dropped | SOFR matches the swaption volatilities and Bloomberg's OAS benchmark. FOMC knots follow the notes and avoid a 20 bp spurious forward spike. 11M dropped because the October 2027 FOMC meeting takes no rate decision, leaving one forward segment (9/16–11/18/2027) for two quotes (Section 1.2 ii, vi) |
| 2026-12-16 | 1.3 Interpolation | Short end is computed as a degree-1 B-spline (Cox–de Boor hat functions, $c_i = TR_i$), replacing `numpy.interp` and the hand-coded slope lookup; `numpy.interp` and the Newton form of $P_1$ kept as test benchmarks. The curve is unchanged (max difference $2.8 \times 10^{-17}$) | One construction for the whole curve; implement the core numerics in the project (Section 1.3 v, vi) |
| 2026-12-15 | 1.3 Interpolation | Spline is computed as a cubic B-spline (Cox–de Boor basis) with coefficients from a project-written tridiagonal LU solve, replacing SciPy `CubicSpline`; SciPy kept only as a test benchmark. The curve is unchanged | Use the construction taught in the course and implement the core numerics in the project (Section 1.3 v, vi) |
| 2026-12-14 | 1.3 Interpolation | Replaced the planned log-linear interpolation on discount factors with linear-plus-cubic-spline interpolation on $TR$; added clamped and natural spline ends; made the cutoff a parameter in `config.yaml` | Follow the course notes' scheme; remove the forward jump at the cutoff and the forward decline at 30Y (Section 1.3 vi) |

## References

- Brent, R. (1971). An algorithm with guaranteed convergence for finding a zero of a function. *The Computer Journal*, 14(4), 422–425. https://doi.org/10.1093/comjnl/14.4.422 (Only the abstract was read.)
- Brent, R. (1973). *Algorithms for Minimization without Derivatives*. Prentice-Hall, Ch. 4. (Cited as the origin of the method; the chapter was not read.)
- Kalotay, A., Williams, G. and Fabozzi, F. (1993). A Model for Valuing Bonds and Embedded Options. *Financial Analysts Journal*, 49(3), 35–46. https://www.jstor.org/stable/4479647 (Pp. 37–46 read, pp. 35–36 in part.)
- Sarkar, S. and Hong, G. (2004). Effective duration of callable corporate bonds: Theory and evidence. *Journal of Banking & Finance*, 28(3), 499–521. https://doi.org/10.1016/S0378-4266(02)00411-9 (Only the abstract was read.)
- Boyarchenko, N., Fuster, A. and Lucca, D. (2015, 2018). Understanding Mortgage Spreads. Federal Reserve Bank of New York Staff Report 674; published in 2019. Revision of April 2015, p. 6 (OAS equation, option cost): https://www.frbsf.org/wp-content/uploads/S03_P2_AndreasFuster.pdf. Revision of June 2018, p. 13 (swap benchmark): https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr674.pdf. (Only these pages were read.)
- Babbel, D. and Zenios, S. (1992). Pitfalls in the Analysis of Option-Adjusted Spreads. *Financial Analysts Journal*, 48(4), 65–69. https://www.jstor.org/stable/4479562
- QuantLib, `ql/experimental/callablebonds/`: `callablebond.cpp` (`CallableBond::OAS` uses the `Brent` solver; conversion of a continuous spread), `treecallablebondengine.cpp` and `discretizedcallablefixedratebond.cpp` (spread on the tree and in the call comparison). Read on 2026-12-26. https://github.com/lballabio/QuantLib
- Freddie Mac (2026). *Form 10-K for 2025*, pp. 70–71 (effective duration and convexity, key-rate duration, rate shocks at constant spreads). https://www.freddiemac.com/investors/financials/pdf/10k_021226.pdf
- MSCI (March 2025). *Fixed Income Data Methodology*, p. 11 (one-factor Hull–White model for bonds with options), pp. 16–17 (effective and key-rate duration). https://support.msci.com/documents/10199/f626ab64-d416-ab6e-ce2a-0dd578dbffac
- ICE (April 2025). *Bond Index Methodologies*, p. 37 (key-rate matched hedge basket), p. 42 (option-adjusted calculations, lognormal short rate). https://www.ice.com/publicdocs/data/Bond_Index_Methodologies.pdf
- Jankowitsch, R., Nashikkar, A. and Subrahmanyam, M. (2011). Price dispersion in OTC markets: A new measure of liquidity. *Journal of Banking & Finance*, 35(2), 343–357. Page numbers are those of the conference version, https://www.bankofcanada.ca/wp-content/uploads/2010/09/jankowitsch_rainer.pdf (Only p. 24 was read.)
- PCAOB. *AS 2501: Auditing Accounting Estimates, Including Fair Value Measurements*, Appendix A, paragraphs .A4–.A8. https://pcaobus.org/oversight/standards/auditing-standards/details/AS2501
- Rannacher, R. (1984). Finite element solution of diffusion problems with irregular data. *Numerische Mathematik*, 43, 309–327. https://eudml.org/doc/132904 (Damping steps after a non-smooth payoff; pp. 309–313 read, the proofs were not.)
- Pooley, D., Vetzal, K. and Forsyth, P. (2003). Convergence remedies for non-smooth payoffs in option pricing. *Journal of Computational Finance*, 6(4), 25–40. Page numbers are those of the author's version of June 2002, https://cs.uwaterloo.ca/~paforsyt/report.pdf (Cell averaging and Rannacher steps; delta and gamma oscillations.)
- Windcliff, H., Forsyth, P. and Vetzal, K. (2004). Analysis of the stability of the linear boundary condition for the Black-Scholes equation. *Journal of Computational Finance*, 8(1). Page numbers are those of the author's version of October 2003, https://cs.uwaterloo.ca/~paforsyt/bc.pdf
- d'Halluin, Y., Forsyth, P., Vetzal, K. and Labahn, G. (2001). A numerical PDE approach for pricing callable bonds. *Applied Mathematical Finance*, 8(1), 49–77. (Call condition on the notice date, boundary conditions, time stepping.)
- Bliss, R. and Ronn, E. (1998). Callable U.S. Treasury Bonds: Optimal Calls, Anomalies, and Implied Volatilities. *Journal of Business*, 71(2), 211–252. https://doi.org/10.1086/209743
- Kalotay, A., Yang, D. and Fabozzi, F. (2007). Refunding efficiency: a generalized approach. *Applied Financial Economics Letters*, 3(3), 141–146. https://doi.org/10.1080/17446540600771076 (Read as web text without page numbers.)
- Vachon, M.-C. and MacKay, A. (2024). A unifying approach for the pricing of debt securities. *Quantitative Finance*, 24(12), 1747–1772. https://doi.org/10.1080/14697688.2024.2423686 (Read in the arXiv version, 2403.06303v3: introduction and Section 6.)
- Chen, H., Cohen, L. and Liu, W. (2022). Calling All Issuers: The Market for Debt Monitoring. NBER Working Paper 29790. https://www.nber.org/papers/w29790
- Federal Home Loan Banks Office of Finance. *Combined Financial Report* for 2024 and for 2025. https://cdn.fhlb-of.com/files/Complete%20Combined%20Financial%20Reports/2024Q4CFR.pdf
- U.S. Treasury Borrowing Advisory Committee (April 2024). *TBAC Charge: Callable Bonds*, slide 11. https://home.treasury.gov/system/files/221/TBACCharge2Q22024.pdf
- Bloomberg (March 2024). *BVAL Government, Supranational, Agency & Investment Grade Corporate Bonds Methodology*, Section 3.2 and Figure 4. https://pdswordpressbucket.s3.ap-southeast-1.amazonaws.com/wp-content/uploads/2025/05/BVAL-Methodology-BBVAL-GSAC1.pdf
- S&P Global Market Intelligence (October 2019). *Corporate Yield Curve Methodology* (liquidity weights). https://www.spglobal.com/_assets/documents/marketplace/dataset-docs/corporate-cyc.pdf
- FixedIncome2025 course notes, Ch. 18 "Finite Difference Method" (Crank–Nicolson, Thomas algorithm).
- FixedIncome2025 course notes, Ch. 5 "Curve Interpolation". https://fixedincome2025.readthedocs.io
- Numerical analysis course lecture notes: LU and Cholesky decomposition (09/17); regression by the normal equations (10/01); interpolating polynomials, Lagrange and Newton forms (10/01); finite-difference methods and solving $Ax = b$ (Lecture 10); B-splines (10/29).
- de Boor, C. (1978). *A Practical Guide to Splines*. Springer. (B-spline derivative formula.)
- FixedIncome2025 course notes, Ch. 6 "Delta Ladder" and Ch. 12 "SOFR Yield Curve Construction". https://fixedincome2025.readthedocs.io
- Board of Governors of the Federal Reserve System (2026). Federal Reserve announces revised tentative schedule of FOMC meetings in 2027. Press release, 12 November 2026. https://www.federalreserve.gov/newsevents/pressreleases/monetary20261112a.htm
- Golub, G. and Van Loan, C. (2013). *Matrix Computations*, 4th ed. Johns Hopkins University Press.
- Heitfield, E. and Park, Y.-H. (2019). Inferring Term Rates from SOFR Futures Prices. FEDS 2019-014, Federal Reserve Board. https://doi.org/10.17016/FEDS.2019.014
- CME Group Benchmark Administration (January 2026). *CME Term SOFR Reference Rates Benchmark Methodology*, version 1.5.1. https://www.cmegroup.com/market-data/files/cme-term-sofr-reference-rates-benchmark-methodology.pdf
- CME Group (October 2022). Special Executive Report 9062 (daily settlement procedure of three-month SOFR futures). https://www.cmegroup.com/notices/ser/2022/10/SER-9062.pdf
- Skov, J. B. and Skovmand, D. (2021). Dynamic Term Structure Models for SOFR Futures. arXiv:2103.11180.
- Hull, J. and White, A. (2000). The General Hull-White Model and Super Calibration. NYU Working Paper FIN-00-024 (page numbers are PDF pages); published in *Financial Analysts Journal*, 57(6), 34–43 (2001). https://archive.nyu.edu/handle/2451/26690
- Pietersz, R. and Pelsser, A. (2005). A Comparison of Single Factor Markov-functional and Multi Factor Market Models. Working paper (page numbers); published in *Review of Derivatives Research*, 13(3), 245–272 (2010). https://doi.org/10.1007/s11147-009-9050-5
- Russo, V. and Torri, G. (2019). Calibration of One-Factor and Two-Factor Hull–White Models Using Swaptions. *Computational Management Science*, 16, 275–295 (page numbers are those of the author's version). https://doi.org/10.1007/s10287-018-0323-z
- Gatarek, D. and Jabłecki, J. (2021). Between Scylla and Charybdis: The Bermudan Swaptions Pricing Odyssey. *Mathematics*, 9(2), 112. https://doi.org/10.3390/math9020112
- Domagała, K. (2026). Calibration of the Hull–White One-Factor Model for Amortizing Bermudan Swaptions: How Much Calibration Is Actually Necessary? arXiv:2611.36234 (preprint).
- Närhi, V. (2026). *Calibration of Bermudan Swaptions*. Master's thesis, Aalto University.
- Trolle, A. and Schwartz, E. (2014). The Swaption Cube. *Review of Financial Studies*, 27(8), 2307–2353. https://doi.org/10.1093/rfs/hhu015
- Adachi, R., Fukasawa, M., Iida, N. et al. (2026). Rough SABR Forward Market Model. arXiv:2509.25975 (preprint).
- Ron, U. (2000). A Practical Guide to Swap Curve Construction. Bank of Canada Working Paper 2000-17. https://doi.org/10.34989/swp-2000-17
- ISDA (May 2026). *SwapsInfo First Quarter of 2026 Review*. https://www.isda.org/a/yd6iE/SwapsInfo-First-Quarter-of-2026-Review.pdf
- Federal Home Loan Bank of Indianapolis (2026). Form 10-K for 2025. https://www.sec.gov/Archives/edgar/data/1331754/000133175426000058/fhlbi-20251231.htm
- Bloomberg. *Fixed Income Index Methodology*. https://assets.bbhub.io/professional/sites/10/Bloomberg-Index-Publications-Fixed-Income-Index-Methodology.pdf
- Keogh, K. (2024). Bootstrapping a SOFR Curve. Blog post, 31 December 2024. https://keogh.dev/posts/bootstrapping-a-sofr-curve/
- Hagan, P. and West, G. (2006). Interpolation Methods for Curve Construction. *Applied Mathematical Finance*, 13(2), 89–129.
- Andersen, L. (2007). Discount Curve Construction with Tension Splines. *Review of Derivatives Research*, 10(3), 227–267.
- Gürkaynak, R., Sack, B. and Wright, J. (2007). The U.S. Treasury Yield Curve: 1961 to the Present. *Journal of Monetary Economics*, 54(8), 2291–2304.
- U.S. Department of the Treasury. Treasury Yield Curve Methodology. https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics/treasury-yield-curve-methodology
- Board of Governors of the Federal Reserve System. Supervisory Stress Test Model Documentation (structure of model documentation used here). https://www.federalreserve.gov/supervisionreg/files/operational-risk-model.pdf
- Board of Governors of the Federal Reserve System, FDIC and OCC (2026). SR 26-2: Revised Guidance on Model Risk Management (supersedes SR 11-7). https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm

**Part IV**

- Berger, D., Milbradt, K., Tourre, F. and Vavra, J. (2024). Refinancing Frictions, Mortgage Pricing and Redistribution. BFI Working Paper 2024-3. https://bfi.uchicago.edu/wp-content/uploads/2024/01/BFI_WP_2024-3.pdf
- Na, Newman and Schlusche (2024). The Evolution of the Federal Reserve's Agency MBS Holdings. FEDS Notes, 20 September 2024, note 15. https://www.federalreserve.gov/econres/notes/feds-notes/the-evolution-of-the-federal-reserves-agency-mbs-holdings-20240920.html
- Boyarchenko, N., Fuster, A. and Lucca, D. (2018). Staff Report 674, revision of June 2018 (link above). Read in full for this part.
- Castelli, F. et al. (2014). Modeling the Budgetary Costs of FHA's Single Family Mortgage Insurance. CBO Working Paper 2014-05. https://www.cbo.gov/sites/default/files/113th-congress-2013-2014/workingpaper/45711-FHA_1.pdf
- LSEG Yield Book (21 August 2025). Predicting daily current coupon changes using neural networks. https://www.lseg.com/en/insights/data-analytics/predicting-daily-current-coupon-changes-using-neural-networks
- LSEG (September 2026). *FTSE Fixed Income Index Guide*, version 3.2, pp. 10–20, 40, 49–54, 131–132. https://www.lseg.com/content/dam/ftse-russell/en_us/documents/ground-rules/ftse-fixed-income-indices-guide.pdf
- Bloomberg (January 2026). *Fixed Income Index Methodology*, pp. 81, 103–107 (link above).
- Stein, H., Belikoff, A., Levin, K. and Tian, X. (2010). Analysis of Mortgage Backed Securities: Before and After the Credit Crisis. SSRN 955358. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=955358
- Levin, A. (2004). Interest Rate Model Selection. *Journal of Portfolio Management*, winter.
- Parrent (February 2023). The Meandering S-Curve. *The Pipeline* 181, Andrew Davidson & Co. https://www.ad-co.com/system/files?file=2023-02%2Feaa620bdcd675b649e0a6222251d50a1%2Ftparrent_february2023.pdf
- RiskSpan (28 November 2022). Incorporating Covid-Era Mortgage Data Without Skewing Your Models. https://riskspan.com/incorporating-covid-era-mortgage-data-without-skewing-your-models/
- Davidson, A. and Levin, A. (2014). *Mortgage Valuation Models*, Ch. 11. Oxford University Press. https://doi.org/10.1093/acprof:oso/9780199998166.003.0012 (two prepayment multipliers fitted to TBA prices)
- LSEG. Open Source Risk Engine, version 1.8.18.0. https://github.com/OpenSourceRisk/Engine
- FHFA (2026). *Prepayment Monitoring Report*, third quarter 2026, Table 2. https://www.fhfa.gov/reports/prepayment-monitoring-report/2026/Q3
