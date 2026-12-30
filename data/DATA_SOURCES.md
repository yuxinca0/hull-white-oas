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
| Used for | Treasury benchmark of the OAS; daily changes up to T as a stand-in for SOFR changes in `scripts/checks/hedge_checks.py` and `scripts/checks/comparables_checks.py` |

To use another year, download that year's CSV from treasury.gov and save it with the name above.

## Bloomberg: SOFR discount curve (licensed, included)

Inputs for the Part I main curve (USD SOFR, Bloomberg curve 490 "S490"), all as of the close of 2026-11-23.
Files are in `data/raw/bloomberg/` and are committed to the repository. The CSV files were typed in by hand from terminal screenshots. The screenshots are not in the repository; the author keeps them locally. Their numbers are quoted here so that each value can be traced.

| File | Contents | Origin |
|---|---|---|
| `s490_members_futures_ois_2026-11-23.xlsx` | Curve members, **version B**: 4 SR3 futures (U26, Z26, H27, M27) + SOFR OIS 11M, 1Y, 18M, 2Y–10Y, 12Y, 15Y, 20Y, 25Y, 30Y, 40Y, 50Y (23 rows). Columns: Term, Unit, Ticker, Bid, Ask, …, Rate Type, Daycount, Freq | ICVS export; original name `USD_SOFRvs.__Fixed_Rate_S490.xlsx` |
| `s490_members_ois_default_2026-11-23.xlsx` | Curve members, **version A** (Bloomberg default): SOFR OIS only, 1W–50Y (32 rows), same columns | ICVS export; original name `490default.xlsx` |
| `sofr_fixings_2026-09-16_2026-11-20.csv` | 46 published SOFR fixings (`sofr_pct`) and the calendar days each one is applied for (`day_weight`; 68 days in total, 9/16 to 11/23) | Screenshots 1–2 (HP SOFRRATE Index) |
| `sr3_settlements_2026-11-23.csv` | Settlement and bid price of SFRU6, SFRZ6, SFRH7, SFRM7, SFRU7, with the 3-month reference period of each | Screenshots 3–7 (HP, `<ticker> COMB Comdty`) |
| `icvs_s490_stripped_futures_ois_2026-11-23.csv` | Bloomberg's stripped curve for version B: node date, market rate, zero rate, discount factor (23 nodes) | Screenshot 9 (ICVS, Stripped Curve) |
| `icvs_s490_stripped_ois_default_2026-11-23.csv` | Bloomberg's stripped curve for version A (32 nodes) | Screenshot 18 (ICVS); tenor labels from screenshot 15 (SWPM Curves) |
| `swpm_1y_cashflows_2026-11-23.csv` | Cash-flow tables of a 1Y receive-fixed SOFR OIS (10MM, coupon 4.68899%): pay dates, accrual dates, days, discount factors | Screenshots 16–17 (SWPM Cashflow); par coupon 4.553700 from screenshot 12 |

The SOFR set has 18 screenshots (HP SOFRRATE, HP SR3 settlements, SWDF settings, ICVS stripped curves and forward analysis, SWPM 1Y swap). Not used: screenshot 10 (6M forwards, only partly visible) and screenshot 11 (SWPM valued on 12/17/2026, after the trade date). Screenshot 3 also shows the U26 final settlement of 96.0607 on 12/16/2026. That price is after the trade date, so it is not used either: U26 is priced at its 11/23 settlement of 96.0650.

**Which files the curve uses.** The formal curve is built from version A only (OIS swaps, 25 of its 32 quotes; the other 7 are held out as a check). Version B, the SR3 prices and the SOFR fixings feed the futures curve, which is kept for comparison. The column `used_in_curve` in the SR3 file refers to that futures curve.

**How to read these files**

- *Units:* rates are in percent, as shown on screen. Futures are prices (rate = 100 − price).
- *Which side:* the curve is built from mid quotes (SWDF: Pay = Mid / Receive = Mid; ICVS Curve Side = Mid). The ICVS market rate equals (Bid + Ask) / 2 from the `.xlsx` to within the screen's rounding (largest difference 4.9e-6 %).
- *The U26 row in version B:* the rate 3.98829% in the `.xlsx` is not 100 − 96.0650 = 3.935%. It is the simple ACT/360 forward from 11/23 to 12/16 that remains after the realized SOFR. To reproduce it, compound the 46 fixings (product 1.0073799, 68 days), then solve (1 + 3.935% · 91/360) = product · (1 + f · 23/360). This gives f = 3.98831% and P(12/16) = 0.9974584.
- *Convexity adjustment:* the other three futures rates in version B are 100 − settlement plus an adjustment of Z26 −0.047 bp, H27 −0.181 bp and M27 −0.390 bp.
- *Zero rates:* continuously compounded, ACT/365, measured from 11/23/2026. exp(−z·t) gives the listed discount factor to within 8e-7, which is the screen's rounding.
- *Interpolation:* Step Forward (Cont), i.e. piecewise-constant instantaneous forwards. Node dates are the end of each future's reference period and the accrual end date (not the pay date) of each swap.
- *Two versions:* versions A and B quote the same rates from 11M to 50Y. Their discount factors on the shared nodes differ by at most 4e-6 (e.g. 11M: 0.959438 vs 0.959441).
- *SOFR holidays:* no fixing is published on 10/12 (Columbus Day) or 11/11 (Veterans Day). The fixing of the business day before covers those days.

**SOFR OIS conventions** (SWPM, 1Y example)

| Item | Value |
|---|---|
| Trade / settle | 11/23/2026; effective date T+2 = 11/25/2026, not adjusted |
| Fixed leg | Annual, ACT/360, Money Mkt basis |
| Floating leg | SOFRRATE compounded daily in arrears, annual, ACT/360; lookback 0, rate cut-off 1; reset business day: no adjustment; spread excluded from compounding |
| Date adjustment | Modified Following on accrual and pay dates; roll backward from maturity |
| Calendars | Accrual FD; fixing GT |
| Payment delay | 2 business days (accrual ends 11/26/2027, payment on 11/30/2027) |
| Check values | 1Y par rate 4.553700%; P(11/25/2026) = 0.999782, P(11/30/2027) = 0.955066, P(11/29/2028) = 0.913033 |

## Federal Reserve: FOMC meeting calendar (public, included)

| Item | Detail |
|---|---|
| File | `data/raw/fed/fomc_decisions.csv` |
| Contents | Decision date (second day of each meeting), meeting, whether a policy decision is announced, source URL |
| Source | federalreserve.gov meeting calendar; revised 2027 schedule, press release of 2026-11-12 (the October 26–27, 2027 meeting announces no policy decision; the December 2027 meeting moved to November 16–17) |
| Used for | Short-end knots of the SOFR curve: a decision on day d takes effect on day d + 1 |

## Bloomberg: FHLB bonds and swaption volatilities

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

Files typed in from the second set of screenshots (bonds and swaption volatilities), used for pricing, calibration, the peers and the checks:

| File | Contents |
|---|---|
| `fhlb_deep_dive_terms_2026-11-23.csv` | Terms and 11/23 prices of the deep-dive bond (from DES, DES Schedules, HP and SRCH; the `source` column names the page and the screenshot) |
| `fhlb_peers_2026-11-23.csv` | Terms and 11/23 BVAL bid/ask of FHLB 4.5 08/27/29, FHLB 5.22 08/29/29 and FHLB 5 06/29/29 |
| `vcub_usd_sofr_atm_normal_2026-11-23.csv` | At-the-money normal volatilities of USD SOFR swaptions, in bp, by expiry and swap tenor (VCUB) |
| `fhlb_peers_extended_2026-11-23.csv` | Terms and 11/23 BVAL bid/ask of FHLB 4 03/23/29 and FHLB 4.223 05/07/29 |
| `oas1_s490_3pm_2026-11-23.csv` | S490 rates on the OAS1 page, "Time Stamp 11/23 3PM", two decimals, in percent (images 5 and 12). Used only by `scripts/checks/oas_checks.py`, to test the time of the curve quotes |
| `fhlb_bval_history_2026-10-30_2026-11-23.csv` | Daily BVAL bid/ask of the deep-dive bond and five of the bonds above, 16 trading days. 11/24 and 11/25 are on the screenshots but are after the trade date, so they are left out |

FHLB 5.25 10/15/29 has no screenshot and is not used.

## Agency MBS (licensed, not included)

These inputs stay in `private/mbs/`, which git ignores. `src/hwoas/mbs/inputs.py` reads them; without them the MBS scripts stop and one test is skipped.

| Item | Source | Used for |
|---|---|---|
| FNCL 6.5 12/26 TBA (01F0626C0): price, collateral assumption, settlement | Bloomberg OAS1 and DES | Benchmark OAS |
| Pool CB8012 (3140QT3W7): price | Bloomberg BVAL | OAS of the pool |
| Pool CB8012: WAC, WAM, loan age, average loan size, November 2026 factor | Fannie Mae PoolTalk | Cash flows |
| Mortgage rate on the trade date | Bloomberg OAS1 | Starting point of the mortgage-rate paths |
| Weekly 30-year mortgage rate, weeks up to the trade date | FRED, MORTGAGE30US (Freddie Mac PMMS) | Prepayment estimation, burnout, lag |
| Loan-level sample files, originations 2018-2026 | Freddie Mac Single-Family Loan-Level Dataset | Prepayment estimation |

`data/processed/prepayment_parameters.json` is in the repository. It holds the estimated model parameters only, written by `scripts/checks/estimate_prepayment.py`; no loan can be recovered from it.
