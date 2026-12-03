# Callable Bonds and Agency MBS under Hull-White: Tree, PDE and Monte Carlo OAS Valuation

Option-adjusted valuation of FHLB callable bonds and a Fannie Mae 30-year UMBS pool under a one-factor Hull-White model, priced off a Treasury curve built as of the trade date **T = 2026-11-23**.

## Data

Market data from Bloomberg and Fannie Mae PoolTalk are licensed and not included. `data/DATA_SOURCES.md` lists every security, field and date used, so anyone with access can rebuild the inputs. Treasury yields are public and included.

| Source | Data | In this repository |
|---|---|---|
| U.S. Treasury (treasury.gov) | Daily Treasury Par Yield Curve Rates | Yes: `data/raw/daily-treasury-rates.csv` |
| Bloomberg | Bond and TBA prices, OAS settings, SOFR swap curve, swaption volatilities, pool factor history | No: place files in `data/raw/bloomberg/` |
| Fannie Mae PoolTalk | Pool characteristics, loan-level and servicer data | No: place files in `data/raw/pooltalk/` |

All inputs are as of the T-date close (2026-11-23). Data published after T are excluded from estimation and used only for out-of-sample checks.

To rebuild the T-date Treasury curve input:

```bash
python scripts/load_par_yields.py
```
