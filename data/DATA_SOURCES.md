# Data sources

Every input used by the project, where it comes from, and whether it is in this repository.
All market data are as of the trade date set in `config.yaml` (currently 2026-11-23 close).

## U.S. Treasury (public, included)

| Item | Detail |
|---|---|
| Dataset | Daily Treasury Par Yield Curve Rates |
| Source | treasury.gov (U.S. Department of the Treasury) |
| File | `data/raw/treasury/daily-treasury-rates-<year>.csv`, one file per calendar year |
| Tenors | 1M, 1.5M, 2M, 3M, 4M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 20Y, 30Y |
| Units | Percent, bond-equivalent (semiannual) par yields |
| Used for | Part I yield curve; history up to T for volatility estimates |

To use another year, download that year's CSV from treasury.gov and save it with the name above.

## Bloomberg (licensed, not included)

Selected securities are fixed before any OAS is computed. File names and field lists will be added when the loaders are written.

**FHLB callable bonds (3NC1, quarterly Bermudan)**

| Role | Bond | CUSIP |
|---|---|---|
| Deep-dive bond | FHLB 5 09/28/29 | 3130BCAL7 |
| Backup and cross-section | FHLB 5.22 08/29/29 | 3130BCF32 |
| Cross-section | FHLB 4 03/23/29 | 3130B9WB2 |
| Cross-section | FHLB 4.223 05/07/29 | 3130BANW3 |
| Cross-section | FHLB 4.5 08/27/29 | 3130BBW84 |
| Cross-section | FHLB 5 06/29/29 | 3130BCBW2 |
| Cross-section | FHLB 5.25 10/15/29 | 3130BCHR7 |

**Non-callable FHLB benchmark (bullet):** to be selected, maturity within about three months of 2029-09-28.

**Agency MBS**

| Role | Security | Identifier |
|---|---|---|
| TBA benchmark | FNCL 6.5 12/26 | TBA CUSIP 01F0626C0 |
| Main pool (low loan balance) | CB8012 | 3140QT3W7 |
| Comparison spec pool | CB8011 | 3140QT3V9 |
| Generic pool (TBA comparison) | MA5273 | 31418E2F6 |

**Market data**

- SOFR swap curve: ICVS curve 490 (USD SOFR), as of T
- Swaption volatilities: VCUB, USD SOFR, normal, ATM, as of T
- Pool factor history: MTG_HIST_FACT for the three pools, from issue to T

## Fannie Mae PoolTalk (licensed, not included)

- Pool characteristics for CB8012, CB8011 and MA5273: loan size, WAC, FICO, LTV, servicer mix
- Monthly security files as a backup source for factor history

## Other public sources (planned)

- FRED MORTGAGE30US (Freddie Mac PMMS 30-year mortgage rate), for the mortgage-rate spread and refinancing incentive
