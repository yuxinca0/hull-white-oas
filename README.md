# Pricing Callable Bonds and Agency MBS under Hull-White

[![tests](https://github.com/yuxinca0/hull-white-oas/actions/workflows/tests.yml/badge.svg)](https://github.com/yuxinca0/hull-white-oas/actions/workflows/tests.yml)

This project values two bonds that the borrower can repay early, on 2026-11-23, with one SOFR curve and one model of interest rates (one-factor Hull-White):

- **A callable agency bond**, FHLB 5% 09/28/29 (CUSIP 3130BCAL7, eight quarterly call dates from 09/28/27), priced with a finite-difference (PDE) solver.
- **An agency mortgage pool**, Fannie Mae 6.5% CB8012 with small loans, priced with Monte Carlo against the FNCL 6.5 TBA, the benchmark contract for such pools.

For both it measures the option-adjusted spread (OAS) and the rate risk.

## Results: callable bond

| Measure | Value |
|---|---|
| OAS at the mid price of 99.38 | **22.7 bp** (16.2 bp at the ask, 29.1 bp at the bid) |
| Z-spread, as if the bond could not be called | 69.3 bp |
| Option cost = Z-spread − OAS | 46.6 bp |
| Effective duration (duration by yield to worst) | 1.66 years (2.60 years) |
| Effective convexity | −51.1 |
| Price implied by five comparable FHLB callables | 99.26 |

- About two thirds of the Z-spread pays for the issuer's call option.
- A hedge sized by yield to worst would be 56% too large.
- The market price is 0.12 above the price implied by the comparable bonds, so the bond looks slightly rich.

![Z-spread split into OAS and option cost](figures/spread_decomposition.png)

## Results: mortgage pool

| Measure | TBA | Pool CB8012 |
|---|---|---|
| Model pay-up of the pool over the TBA | | **47.7/32** (two standard errors 0.27/32) |
| OAS | 76.7 bp | 77.2 bp |
| Effective duration | 3.58 years | 3.89 years |
| Effective convexity, divided by 100 | −1.91 | −1.15 |

- Small loans refinance less, so the pool gains more when rates fall: 3.5 points against 2.7 for a 100 bp move.
- The simulation is accurate, but the answer depends on how fast borrowers prepay. Speeds from other years since 2018 move the pay-up by −11 to +11/32.
- With these assumptions the gap between model and market changes sign. **The data do not show whether the pool is cheap or rich.** The speed level is provisional and will be set again from dealer forecasts.

![Change in the pay-up by assumption](figures/mbs_pay_up_sensitivity.png)

## Method: callable bond

<img src="docs/pricing_flow.png" width="680" alt="Flowchart: swap quotes give the SOFR curve; the curve and swaption volatilities give the Hull-White model; the curve, model and bond price give the OAS, then rate risk and a price from comparable bonds">

Paths are under `src/hwoas/` unless they start with `scripts/`. The price from comparables applies the same model to five similar bonds; this bond's own price is not used there.

1. **Curve.** 25 SOFR OIS quotes are solved together by Newton's method. Short-end forwards change only on FOMC days.
2. **Model.** Mean reversion *a* = 0.0854 comes from 12 swaptions near the bond, and volatility *σ* = 131.46 bp from the 8 swaptions that match its call dates and maturity.
3. **Price.** A Crank-Nicolson solver works backward from maturity and applies each call on its notice date, 5 business days before the call date.
4. **OAS.** Brent's method finds the constant spread over SOFR that makes the model price equal the market price.

## Method: mortgage pool

Code in `src/hwoas/mbs/`. The curve is the same; *a* = 0.0391 and *σ* = 117.2 bp come from 16 swaptions on 2-year and 10-year swaps.

1. **Rates.** 10 × 1,024 Sobol paths with a Brownian bridge, drawn from the exact distribution of the model.
2. **Mortgage rate.** 10-year swap rate plus today's spread.
3. **Prepayments.** Housing turnover plus a refinancing curve that depends on loan size, estimated on Freddie Mac loan-level data.
4. **Value.** The TBA price gives its OAS. The pool priced at that OAS gives the pay-up.

The curve, calibration and pricing code is written from scratch to show how each step works. Libraries provide only basic pieces: array operations, Sobol points, the tridiagonal solve inside each PDE step, the normal distribution function and simple linear interpolation. The results are checked against SciPy, NumPy and closed-form formulas. A [table in the methodology](docs/methodology.md#numerical-methods-and-where-they-are) lists each numerical method, its file and its check.

## How it is checked

- 232 tests, run on Python 3.10 and 3.13. One needs licensed inputs and is skipped without them.
- The OAS from the finite-difference solver and from a separate numerical integration agree to 0.001 bp after grid extrapolation.
- The curve code reproduces Bloomberg's discount factors to 7.5 × 10⁻⁷ up to 20 years when given the same inputs.
- Simulated discount factors and swaption prices match the closed-form formulas.

## Run it

Requires Python 3.10 or later.

```bash
python -m pip install -e ".[dev]"
python -m pytest -m "not slow"   # 211 tests, under a minute
python -m pytest                 # all 232 tests, about 2 minutes
python run_all.py                # headline results, about 2 minutes
python run_all.py --check        # recompute them and compare with results/
python run_all.py --all          # every callable-bond result and figure, about 20 minutes
python run_all.py --mbs          # mortgage results, about 1 minute; needs licensed inputs
```

Price a quote (about 15 seconds):

```
$ python scripts/price_bond.py --clean 99.38 --face 10

FHLB 5 09/28/29    trade 2026-11-23, settle 2026-11-24

Price      clean 99.3800   accrued 0.7778   dirty 100.1578
           BVAL 99.273 / 99.488

Spread     OAS 22.7 bp   Z-spread 69.3 bp   option cost 46.6 bp

Risk       duration 1.66   convexity -51.1
USD 10 mm  DV01 $1,665 per bp   vega -$753 per bp of vol

Hedge      pay fixed: 1Y $4.8 mm   2Y $2.3 mm   3Y $2.6 mm

Value      comparables imply OAS 30.1 bp, price 99.256
           quote is rich: +0.124 in price, -7.4 bp in OAS
           largest miss of the line on the comparables: 0.029
```

## Where to look

| Path | Content |
|---|---|
| `src/hwoas/curve/` | Bootstrap and interpolation |
| `src/hwoas/model/` | Hull-White formulas and calibration |
| `src/hwoas/pricing/` | Finite-difference solver, OAS, duration |
| `src/hwoas/mbs/` | Rate paths, prepayment model, cash flows, OAS and risk of the mortgage pool |
| `scripts/`, `scripts/checks/` | Main results; checks and alternative methods |
| [`results/`](results/README.md) | Output files and the script that writes each one |
| [`docs/methodology.md`](docs/methodology.md) | Choices, evidence and limitations; starts with a one-page summary |

## Data

[`data/DATA_SOURCES.md`](data/DATA_SOURCES.md) lists every input. Treasury and Federal Reserve data are public. Bloomberg values were typed in from terminal screens or exported from the terminal, and remain subject to Bloomberg's terms of use; the screenshots are not published. Tests that need Bloomberg data are skipped when the files are absent. The mortgage inputs (Bloomberg, Fannie Mae PoolTalk, Freddie Mac loan data) are not in the repository; their results are model outputs only.

## Limitations

- One bond and one pool on one date. The results do not show how the models perform over time.
- The callable bond's OAS has not yet been compared with Bloomberg's.
- The prepayment model missed the speed-up of late 2025. Tested on 2026Q3, a quarter not used before, its speeds were about a third too fast.
- Curve quotes and bond prices are not from the same moment. This could move the OAS by up to 3 bp.
- Only at-the-money volatilities are used, although the call strike is 50 to 66 bp away from the forward rates.
- The issuer is assumed to call whenever it is optimal. If it missed half of those calls, the OAS would be 8.5 bp higher.
