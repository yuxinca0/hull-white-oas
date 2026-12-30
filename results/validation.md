# Validation results

Trade date: 2026-11-23. Layers and kinds of evidence are defined in `docs/methodology.md`, Section 0.1.

Filled in by hand from the test or file in the "Source" column; `python run_all.py --all` rebuilds the files. "Pending" means the check is planned but not yet implemented.

## Verification

| Layer | Component | Check | Measured | Tolerance | Status | Source |
|---|---|---|---|---|---|---|
| V1 | Market data | Rows after the trade date dropped; percent converted to decimal | 2/2 tests passed | All pass | Pass | `tests/test_treasury.py` |
| V1 | Config | Trade date read from `config.yaml` and not repeated in the code; curve dates that follow from it | 3/3 tests passed | All pass | Pass | `tests/test_config.py` |
| V1 | Interpolation | Knots, piecewise-constant forwards (right-continuous at knots), short end vs `numpy.interp`, continuity at cutoff, flat end, $\int f = TR$, extrapolation, bad inputs | 23/23 tests passed | All pass | Pass | `tests/test_interpolation.py` |
| V1 | Linear solver | LU without pivoting on the cubic spline system: min relative pivot, condition number (Treasury 3–30Y test knots) | 0.81; 24.0 | > 0.5; < 100 | Pass | `tests/test_bspline.py` |
| V1 | Linear solver | Same check on the SOFR 3Y–50Y knots | 0.90; 46.1 | > 0.5; < 100 | Pass | `tests/test_bootstrap.py` |
| V1 | Linear solver | Tridiagonal LU vs `numpy.linalg.solve`; zero pivot and bad lengths rejected | 5/5 tests passed | All pass | Pass | `tests/test_linalg.py` |
| V1 | Linear solver | Dense LU with partial pivoting vs `numpy.linalg.solve`; $PA = LU$; zero leading pivot; several right-hand sides; singular matrix rejected | 5/5 tests passed | All pass | Pass | `tests/test_linalg.py` |
| V1 | Dates | FD holidays; Modified Following; SWPM 1Y/2Y schedules (366/367 days, pay 11/30/2027, 11/29/2028); 18M front stub; all 23 + 32 Bloomberg knot dates | 7/7 tests passed | All exact | Pass | `tests/test_dates.py` |
| V1 | Instruments | Futures and swap gradients vs finite differences; constraint rows; convexity adjustments; latest SOFR as continuous forward | 7/7 tests passed | $10^{-7}$ relative | Pass | `tests/test_instruments.py` |
| V1 | Bootstrap | Analytic Jacobian vs central finite differences (linear and spline) | Agree to $10^{-7}$ relative | $10^{-7}$ | Pass | `tests/test_bootstrap.py` |
| V1 | Bootstrap | Newton iterations and convergence; benchmark `scipy.optimize.root` | 4 iterations, quadratic; knots agree to $10^{-11}$ | ≤ 6; $10^{-11}$ | Pass | `tests/test_bootstrap.py` |
| V2 | Spline | Cubic B-spline vs SciPy (coefficients, basis, $s, s', s''$) and a dense $4n \times 4n$ solve, 3–30Y tenors | Max difference $8.9 \times 10^{-16}$ | $10^{-12}$ | Pass | `tests/test_bspline.py` |
| V2 | Spline | Degree-1 B-spline vs `numpy.interp` and Newton-form $P_1$ ($s$, $s'$), 1M–3Y tenors | Max difference $2.8 \times 10^{-17}$; 24/24 tests passed (both degrees) | $10^{-12}$ | Pass | `tests/test_bspline.py` |
| V2 | Bootstrap | FixedIncome notes Ch. 12 swaps: $P(0,1) = 0.96511029763$, $R(0,1) = 3.551289\%$, $P(0,2) = 0.93542$ | Exact to printed digits | Printed digits | Pass | `tests/test_bootstrap.py` |
| V2 | Bootstrap | Notes Ch. 12 futures with FOMC steps: $f_1 = 3.889\%$, $f_2$–$f_4$ | $f_1$ exact; $f_2$–$f_4$ within 0.004 bp (notes round $f_1$ first; with $f_1 = 3.889\%$ all digits match) | $5 \times 10^{-7}$ | Pass | `tests/test_bootstrap.py` |
| V2 | Bootstrap | Sep26 contract: realized SOFR + 96.0650 → stub rate, $P(12/16)$ | 3.98831% (Bloomberg 3.98829%); 0.997458 | $3 \times 10^{-7}$ | Pass | `tests/test_instruments.py` |
| V2 | Tree, PDE | Non-callable bond price vs closed form | — | TBD | Pending | — |
| V2 | PDE | One call date with 5 business days' notice vs closed form (per 100) | $1.4 \times 10^{-5}$ | $10^{-4}$ | Pass | `tests/test_pde.py` |
| V2 | PDE | Exact edge values at 1.5 standard deviations: bond without the call vs discounted cash flows (per 100) | Within tolerance | $10^{-5}$ | Pass | `tests/test_pde_checks.py` |
| V2 | Calibration | Recover known $a$ and $\sigma$ from model-generated swaption vols | $a$ to $10^{-6}$, $\sigma$ to $10^{-9}$ relative | $10^{-6}$; $10^{-9}$ | Pass | `tests/test_hull_white.py` |
| V3 | Bootstrap | Max repricing error of the 25 curve instruments (formal curve) | $1.2 \times 10^{-15}$ | $10^{-12}$ | Pass | `tests/test_bootstrap.py` |
| V3 | Curve | Minimum forward rate, 0–50Y | 2.52% (near 50Y) | > 0 | Pass | `tests/test_bootstrap.py` |
| V3 | Curve | Forward jump at the 3Y knot | $< 10^{-12}$ | $< 10^{-10}$ | Pass | `tests/test_bootstrap.py` |
| V3 | Curve | Forwards constant between FOMC days | Exact | $10^{-14}$ | Pass | `tests/test_bootstrap.py` |
| V3 | Curve | Sensitivity to each quote: analytic $J^{-1}$ vs rebuilding the curve | Central difference: $10^{-7}$ relative; notes' one-sided 1 bp bump: worst 0.5% (50Y), its $O(h)$ error | $10^{-7}$; 1% | Pass | `tests/test_bootstrap.py` |
| V3 | Curve | Seven OIS quotes up to 1Y held out of the fit | Largest error 0.48 bp (3W); 0.05 bp from 3M on | 0.5 bp; 0.1 bp from 3M | Pass | `tests/test_bootstrap.py` |
| V3 | Curve | First segment vs the latest SOFR fixing (not an input) | 3.976% vs 3.974% | 1 bp | Pass | `tests/test_bootstrap.py` |
| V3 | PDE / OAS | Production OAS by a second method (quadrature over the notice dates) vs PDE extrapolated to zero grid size | 22.6886 vs 22.6886 bp | 0.001 bp | Pass | `tests/test_gaussian.py`, `results/quadrature_check.csv` |
| V2 | OAS | Z-spread from discounted cash flows vs the PDE without the call and vs `scipy.optimize.brentq` | $2 \times 10^{-5}$ bp; $10^{-7}$ bp | $10^{-6}$ per 100; $10^{-7}$ bp | Pass | `tests/test_pde.py`, `tests/test_oas_checks.py` |
| V3 | OAS | Price strictly decreasing in the spread, −200 to 500 bp, four bonds; option value = option cost × spread sensitivity | Holds; to $10^{-3}$ per 100 | Strict; $10^{-3}$ | Pass | `tests/test_oas_checks.py` |

## Validation

| Kind | Component | Check | Measured | Criterion | Status | Source |
|---|---|---|---|---|---|---|
| Benchmarking | Bootstrap | Replication of Bloomberg ICVS curve 490 (same inputs, TR linear), both member sets: max discount-factor difference | Up to 20Y: $7.5 \times 10^{-7}$ (screen rounding $5 \times 10^{-7}$). 25Y–50Y: $3.5 \times 10^{-6}$ (zero rate ≤ 0.006 bp), systematic, cause not found | $10^{-6}$ to 20Y; $4 \times 10^{-6}$ beyond | Pass | `tests/test_bootstrap.py` |
| Benchmarking | Bootstrap | Replication of SWPM 1Y swap discount factors 0.999782, 0.955066, 0.913033 | 0.999782, 0.955066, 0.913036 | $5 \times 10^{-7}$; $4 \times 10^{-6}$ | Pass | `tests/test_bootstrap.py` |
| Benchmarking | Bootstrap | Short-end construction: 8 OIS vs SR3 futures at settlement and at the bid, all on FOMC knots | Step on 9/16/2027: 1.5, 13.3 and 0.2 bp; OAS 22.67, 22.92 and 22.67 bp | Reported | Reported | `scripts/checks/compare_short_end.py`, Section 1.2 vi |
| Benchmarking | Interpolation | Four spline end-condition variants (0–50Y) | Variant C: no jump at 3Y, forward 2.52% at 50Y; A/B: 1.8/2.3 bp jump, 0.78 bp zero-rate difference at 45.7Y | Reported | Reported | `scripts/checks/compare_interpolation.py` |
| Benchmarking | Callable bond | PDE vs Monte Carlo + LSM price difference | — | < 2 MC standard errors | Pending | — |
| Sensitivity | Callable bond | OAS under other call rules (cancellable swap, refinancing cost, missed calls) | +0.0 to +1.0 bp; +1.0 to +8.5 bp for 10% to 50% missed calls; the bond keeps the lowest OAS of the four | Reported | Reported | `results/call_behaviour.csv`, `scripts/checks/pde_checks.py` |
| Benchmarking | Callable bond | OAS over the Treasury par curve | 12.33 bp against 22.67 over SOFR; the order of the four bonds is unchanged | Reported | Reported | `results/oas_benchmark.csv` |
| Data quality | Curve, callable bond | Time of the curve quotes: 1Y rate implied by SR3 prices vs OAS1 (3PM) and ICVS | ICVS is later than 15:00, the bond price is read as 16:00; OAS +3.05 bp on the 3PM curve | Same time | Open | `results/curve_timing.csv`, `results/oas_timing.csv` |
| Sensitivity | Callable bond | OAS by class of uncertainty: market price, model choice, assumptions with a direction | −6.5 to +6.4; −0.5 to +0.8; −4.0 to +8.5 bp; the bond keeps the lowest OAS of the four | Reported | Reported | `results/oas_uncertainty.csv` |
| Benchmarking | Callable bond | Model OAS vs Bloomberg OAS on the trade date | — | Reported | Pending | — |
| Benchmarking | MBS | Pay-up, OAS, duration and convexity vs Bloomberg OAS1 | Kept in `private/mbs/results/mbs_vs_market.csv` (licensed) | Reported | Reported | `scripts/run_mbs.py` |
| Benchmarking | MBS | Simulated discount factors and 10-year swaptions vs closed forms | Within 0.0001; within 0.2 bp of notional | Reported | Reported | `results/mbs_rate_checks.csv` |
| Numerical accuracy | MBS | Two standard errors, 10 × 1,024 paths | Pay-up 0.27/32, OAS gap 0.17 bp, TBA OAS 0.27 bp | 1/32, 1 bp, 1 bp | Pass | `results/mbs_convergence.csv` |
| Sensitivity | MBS | Pay-up under 24 changes of one assumption and two joint cases | −11.4 to +25.5/32; joint −8.1 and +49.5/32 | Same sign of the gap to the market, above 2/32 | Not met: cannot tell | `results/mbs_assumptions.csv` |
| Outcomes analysis | Prepayment | Model CPR vs actual CPR in FHFA 2026Q3, coupons 6.0, 6.5 and 7.0%, not used in the estimation | Average 25.2 against 18.95; RMSE 6.7 points, against 7.6 for "last quarter's speed" | Reported | Reported: model too fast | Methodology, Part IV viii (one-off) |
| Outcomes analysis | Callable cross-section | Leave-one-out price error on 16 dates, line on moneyness | Inside half the bid–ask spread for 70 of 80; on 11/23 for 5 of 5, largest 0.029 per 100 | Half the bid–ask spread | Partly met | `results/comparables_loo_history.csv` |
| Sensitivity | Callable cross-section | Richness of the deep-dive bond against the line, 20 sets of assumptions | 6.5 to 8.3 bp; the order of the six bonds never changes | Reported | Reported | `results/comparables_assumptions.csv` |
| Outcomes analysis | Risk | Daily BVAL price changes against model predictions, 15 days, slope through the origin | 0.93 (standard error 0.15); without the call 0.53 (0.10) | 1 within 2 standard errors | Pass for this bond; 4.223% and 4% bonds 1.11 and 1.16 | `results/duration_backtest.csv` |
| Outcomes analysis | Hedge | Share of daily risk removed under the 223 Treasury curve moves of 2026 | Three swaps 99.9%; 3Y only 94.8%; 3Y sized by yield to maturity 37.0% | Reported | Reported | `results/hedge_curve_moves.csv` |
| Outcomes analysis | Risk | Price roll-forward error vs full repricing, ±10 to ±100 bp | — | Reported (32nds) | Pending | — |
| Sensitivity | All | OAS and price vs $\sigma$, $a$, S-curve slope | — | Reported | Pending | — |

### Sensitivity to the interpolation cutoff

Method C, each cutoff bootstrapped separately; changes are measured against the 3Y cutoff in `config.yaml`. Price columns are filled once Parts III and IV are implemented.

| Cutoff | Max zero-rate change vs 3Y, 0–50Y (bp) | Callable bond price change (32nds) | MBS price change (32nds) | Status |
|---|---|---|---|---|
| 2Y | 0.48 (at 2.4Y) | — | — | Curve done; prices pending |
| 3Y (used) | 0 | 0 | 0 | Baseline |
| 5Y | 0.15 (at 4.5Y) | — | — | Curve done; prices pending |
