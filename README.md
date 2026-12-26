# Callable Bonds and Agency MBS under Hull-White: Tree, PDE and Monte Carlo OAS Valuation

[![tests](https://github.com/yuxinca0/hull-white-oas/actions/workflows/tests.yml/badge.svg)](https://github.com/yuxinca0/hull-white-oas/actions/workflows/tests.yml)

## Callable bond paper (tag `v1.0-callable-bond`)

Tag `v1.0-callable-bond` holds the code, data and results for the paper *Pricing a Callable Agency Bond under Hull-White: Option-Adjusted Spread, Hedging and Relative Value*. It covers one bond, FHLB 5 09/28/29 (CUSIP 3130BCAL7), on the trade date 2026-11-23:

- SOFR discount curve from 4 SOFR futures and 18 SOFR OIS quotes (Newton's method, LU with partial pivoting, linear and cubic B-splines)
- One-factor Hull-White model with $a = 0.03$, $\sigma$ fitted to the 8 co-terminal swaptions (Jamshidian's formula, Gauss-Newton)
- Crank-Nicolson finite-difference pricer (tridiagonal LU, Rannacher steps, cell averaging) and OAS by Brent's method
- Z-spread and option cost, effective vs yield-to-worst duration, comparison with three FHLB peers, OAS valuation uncertainty

Main result: OAS 23.2 bp at the BVAL mid price (16.8 to 29.6 bp ask to bid), Z-spread 69.3 bp, effective duration 1.67 years.

These are the results at the tag. Later code decides each call on the notice date, 5 business days before the call date as the bond terms require: OAS 23.7 bp (17.2 to 30.0 bp ask to bid), effective duration 1.67 years. The short end of the curve then moved from SOFR futures to 8 SOFR OIS quotes (`docs/methodology.md`, Section 1.2 vi), and the mean reversion is now estimated from 12 swaptions near the bond ($a$ = 0.085, $\sigma$ = 131.5 bp; Part II) instead of fixed at 0.03. This gives the current results: OAS 22.7 bp (16.2 to 29.1 bp ask to bid), effective duration 1.66 years.

At this tag the discount curve is the SOFR curve, not the Treasury curve described below, and the agency MBS, tree and Monte Carlo parts are not yet implemented.

To reproduce the paper's results, check out the tag first:

```bash
git checkout v1.0-callable-bond
python -m pip install -e ".[dev]"
python -m pytest                        # 133 tests
python scripts/run_callable.py          # curve, calibration, PDE convergence, OAS, risk
python scripts/oas_error_budget.py      # valuation uncertainty
python scripts/peer_oas.py              # peer comparison
python scripts/pricing_analysis.py      # price from comparable bonds
python scripts/duration_comparison.py   # effective vs yield-to-worst duration
python scripts/make_figures.py          # figures
```

Outputs are written to `results/` and `figures/`. Design choices, alternatives and test evidence are documented in `docs/methodology.md`.

## Full project (in progress)

Option-adjusted valuation of FHLB callable bonds and a Fannie Mae 30-year UMBS pool under a one-factor Hull-White model, priced off a Treasury curve built as of the trade date **T = 2026-11-23**.

## Data

The Bloomberg data used for the callable bond paper are included in `data/raw/bloomberg/`, together with the screenshots they were transcribed from; they remain subject to Bloomberg's terms of use. Fannie Mae PoolTalk data are not included. `data/DATA_SOURCES.md` lists every security, field and date used. Treasury yields are public and included.

| Source | Data | In this repository |
|---|---|---|
| U.S. Treasury (treasury.gov) | Daily Treasury Par Yield Curve Rates | Yes: `data/raw/treasury/daily-treasury-rates-<year>.csv`, one file per year |
| Bloomberg | SOFR curve members and fixings, SOFR futures settlements, swaption volatilities (VCUB), FHLB bond terms and BVAL prices | Yes: `data/raw/bloomberg/` |
| Bloomberg | TBA prices, OAS settings, pool factor history (MBS part) | No: place files in `data/raw/bloomberg/` |
| Fannie Mae PoolTalk | Pool characteristics, loan-level and servicer data | No: place files in `data/raw/pooltalk/` |

All inputs are as of the T-date close (2026-11-23). Data published after T are excluded from estimation and used only for out-of-sample checks.

## Setup and reproduction

Requires Python 3.10 or later. From the repository root:

```bash
python -m pip install -e ".[dev]"   # install the hwoas package and test tools
python -m pytest                    # run the tests
python scripts/load_par_yields.py   # rebuild the T-date Treasury curve input
```

Use `python -m pip` rather than `pip` so the package is installed into the same Python that runs the code.

Run parameters such as the trade date are set once in `config.yaml`; command-line flags override them for a single run (see `python scripts/load_par_yields.py --help`).
