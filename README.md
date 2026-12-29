# Callable Bond Pricing: One-Factor Hull-White Model

[![tests](https://github.com/yuxinca0/hull-white-oas/actions/workflows/tests.yml/badge.svg)](https://github.com/yuxinca0/hull-white-oas/actions/workflows/tests.yml)

This project values a callable agency bond, FHLB 5% 09/28/29 (CUSIP 3130BCAL7, eight quarterly call dates from 09/28/27), on 2026-11-23. It builds the SOFR curve, calibrates a one-factor Hull-White model to swaption volatilities, prices the bond with a finite-difference solver, and measures its option-adjusted spread (OAS), its rate risk, and its value against similar FHLB bonds.

## Results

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

## Method

```mermaid
flowchart TD
    quotes["<b>SOFR swap quotes</b><br/>25 OIS rates, FOMC dates"]
    vols["<b>Swaption volatilities</b><br/>at-the-money, normal"]
    bond["<b>Bond terms and price</b><br/>FHLB 5% 09/28/29"]

    curve["<b>SOFR curve</b><br/>curve/bootstrap.py"]
    model["<b>Hull-White calibration</b><br/>model/calibration.py<br/>a = 0.0854, σ = 131.46 bp"]
    oas["<b>Price and OAS</b><br/>pricing/pde.py<br/>pricing/callable_bond.py<br/>OAS = 22.7 bp at 99.38"]

    risk["<b>Rate risk and hedge</b><br/>pricing/risk.py<br/>duration = 1.66 years"]
    peers["<b>Price from comparables</b><br/>scripts/pricing_analysis.py<br/>implied price = 99.26"]

    quotes --> curve
    curve --> oas
    curve --> model
    vols ---> model
    model --> oas
    bond ----> oas
    oas --> risk
    oas --> peers

    classDef input fill:#EFEFEF,stroke:#5E5E5E,color:#2C2C2C
    classDef step fill:#EEEDFE,stroke:#534AB7,color:#26215C
    classDef output fill:#E1F5EE,stroke:#0F6E56,color:#04342C
    class quotes,vols,bond input
    class curve,model,oas step
    class risk,peers output
```

Paths are under `src/hwoas/` unless they start with `scripts/`. The price from comparables applies the same model to five similar bonds; this bond's own price is not used there.

1. **Curve.** 25 SOFR OIS quotes are solved together by Newton's method. Short-end forwards change only on FOMC days.
2. **Model.** Mean reversion *a* = 0.0854 comes from 12 swaptions near the bond, and volatility *σ* = 131.46 bp from the 8 swaptions that match its call dates and maturity.
3. **Price.** A Crank-Nicolson solver works backward from maturity and applies each call on its notice date, 5 business days before the call date.
4. **OAS.** Brent's method finds the constant spread over SOFR that makes the model price equal the market price.

The curve, calibration and pricing code is written from scratch to show how each step works. Libraries provide only basic pieces: array operations, the tridiagonal solve inside each PDE step, the normal distribution function and simple linear interpolation. The results are checked against SciPy, NumPy and closed-form formulas. A [table in the methodology](docs/methodology.md#numerical-methods-and-where-they-are) lists each numerical method, its file and its check.

## How it is checked

- 220 tests, run on Python 3.10 and 3.13.
- The OAS from the finite-difference solver and from a separate numerical integration agree to 0.001 bp after grid extrapolation.
- The curve code reproduces Bloomberg's discount factors to 7.5 × 10⁻⁷ up to 20 years when given the same inputs.

## Run it

Requires Python 3.10 or later.

```bash
python -m pip install -e ".[dev]"
python -m pytest -m "not slow"   # 199 tests, under a minute
python -m pytest                 # all 220 tests, about 2 minutes
python run_all.py                # headline results, about 2 minutes
python run_all.py --check        # recompute them and compare with results/
python run_all.py --all          # every result and figure, about 20 minutes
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
| `scripts/`, `scripts/checks/` | Main results; checks and alternative methods |
| [`results/`](results/README.md) | Output files and the script that writes each one |
| [`docs/methodology.md`](docs/methodology.md) | Choices, evidence and limitations; starts with a one-page summary |

## Data

[`data/DATA_SOURCES.md`](data/DATA_SOURCES.md) lists every input. Treasury and Federal Reserve data are public. Bloomberg values were typed in from terminal screens or exported from the terminal, and remain subject to Bloomberg's terms of use; the screenshots are not published. Tests that need Bloomberg data are skipped when the files are absent.

## Limitations

- One bond on one date. The results do not show how the model performs over time.
- The OAS has not yet been compared with Bloomberg's.
- Curve quotes and bond prices are not from the same moment. This could move the OAS by up to 3 bp.
- Only at-the-money volatilities are used, although the call strike is 50 to 66 bp away from the forward rates.
- The issuer is assumed to call whenever it is optimal. If it missed half of those calls, the OAS would be 8.5 bp higher.

**Next:** agency MBS with Monte Carlo simulation (not in this repository yet).
