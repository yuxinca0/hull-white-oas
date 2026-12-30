"""Estimate the prepayment model on Freddie Mac loan-level data and write data/processed/prepayment_parameters.json.

  python scripts/checks/estimate_prepayment.py            multipliers by period, from the stored long-run curve (minutes)
  python scripts/checks/estimate_prepayment.py --shape    also re-estimate the long-run curve (slow)
  python scripts/checks/estimate_prepayment.py --cohorts  first rebuild the cohort counts from the raw sample files

Data: sample files of the Single-Family Loan-Level Dataset, 30-year fixed-rate loans originated 2018-2026, months up to
2025-09. Loans are grouped by quarter of first payment, note rate (1/8) and size class; only monthly counts of loans and
prepayments are kept. They stay in private/mbs/freddie/ because the terms forbid passing the data on.

Likelihood: sum over cohorts and months of e ln h + (n - e) ln(1 - h), with n loans, e prepayments and h the SMM of
`hwoas.mbs.prepayment` times business days / 21, plus a weak pull of the shape towards its starting values.
"""

import argparse
import json
import zipfile

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from hwoas.mbs.inputs import PRIVATE, monthly_mortgage_rates
from hwoas.mbs.prepayment import PARAMETERS, SIZE_LIMITS, load_parameters

FREDDIE = PRIVATE / "freddie"
YEARS = range(2018, 2027)
LAST = 2025 * 12 + 8                       # 2025-09, months counted as 12 * year + month - 1
LAGS = (1, 2, 3)
START = np.r_[np.log(.006), .15, .2, 5.5, np.log(15), np.log(.05), .8, np.log(.25), np.log(6), -.6, -.4, -.2, .1, .2, 0, 0, 0, 0, 0]
BOUNDS = [(None, None), (0, 2), (0, .8), (3, 8), (np.log(2), np.log(40)), (None, np.log(.5)), (-1, 3),
          (np.log(.05), np.log(1.5)), (np.log(1), np.log(30))] + [(-3, 3)] * 10


def month_index(yyyymm: pd.Series) -> pd.Series:
    return (yyyymm // 100) * 12 + yyyymm % 100 - 1


def build_cohorts(year: int) -> None:
    """Monthly loan and prepayment counts per cohort of one origination year."""
    z = zipfile.ZipFile(FREDDIE / f"sample_{year}.zip")
    loans = pd.read_csv(z.open(f"sample_orig_{year}.txt"), sep="|", header=None, usecols=[1, 10, 12, 15, 19, 21], dtype=str)
    loans.columns = ["first_payment", "upb", "rate", "amortization", "id", "term"]
    loans = loans[(loans["amortization"] == "FRM") & (loans["term"].astype(int) == 360)].astype({"upb": float, "rate": float, "first_payment": int})
    loans["bucket"], loans["sz"] = (loans["rate"] * 8).round() / 8, np.digitize(loans["upb"], np.array(SIZE_LIMITS) + 1)
    loans["fpm"] = month_index(loans["first_payment"])
    loans["quarter"] = loans["fpm"] // 3
    keys = ["quarter", "bucket", "sz"]
    cohorts = loans.groupby(keys, as_index=False).agg(rate=("rate", "mean"), fpm=("fpm", "mean"))
    cohorts["c"] = range(len(cohorts))
    cohort_of = loans.merge(cohorts[[*keys, "c"]], on=keys).set_index("id")["c"]
    parts = []
    for chunk in pd.read_csv(z.open(f"sample_perf_{year}.txt"), sep="|", header=None, usecols=[0, 1, 8], dtype=str, chunksize=1_500_000):
        chunk.columns = ["id", "period", "zero_balance"]
        c = cohort_of.reindex(chunk["id"]).to_numpy()
        keep = ~np.isnan(c)
        code = chunk["zero_balance"][keep]
        prepaid = (code == "01").to_numpy()
        other = code.notna().to_numpy() & ~prepaid
        parts.append(pd.DataFrame({"c": c[keep].astype(int), "t": month_index(chunk["period"][keep].astype(int)).to_numpy(),
                                   "n": (~other).astype(int), "e": prepaid.astype(int)}).groupby(["c", "t"]).sum())
    counts = pd.concat(parts).groupby(level=[0, 1]).sum().reset_index().merge(cohorts[["c", "rate", "fpm", "sz"]], on="c")
    (FREDDIE / "cohorts").mkdir(exist_ok=True)
    counts.assign(v=year).to_csv(FREDDIE / "cohorts" / f"cohorts_{year}.csv", index=False)


class Sample:
    """Cohort-by-month arrays of loans, prepayments, age and incentive for one lag."""

    def __init__(self, lag: int) -> None:
        d = pd.concat([pd.read_csv(FREDDIE / "cohorts" / f"cohorts_{y}.csv") for y in YEARS])
        d = d[d["t"] <= LAST]
        d["id"] = d["v"] * 10000 + d["c"]
        cohort = d.groupby("id").first()
        row, first = pd.Series(range(len(cohort)), index=cohort.index), int(d["t"].min())
        self.t = np.arange(first, LAST + 1)
        self.n, self.e = (np.zeros((len(cohort), len(self.t))) for _ in range(2))
        self.n[row[d["id"]], d["t"] - first], self.e[row[d["id"]], d["t"] - first] = d["n"], d["e"]
        rates = monthly_mortgage_rates()
        market = np.array([rates[pd.Period(year=(t - lag) // 12, month=(t - lag) % 12 + 1, freq="M")] for t in self.t])
        self.x = cohort["rate"].to_numpy()[:, None] - market
        self.age = np.clip(self.t - cohort["fpm"].to_numpy()[:, None] + 1, 0, None)
        self.size = cohort["sz"].to_numpy(dtype=int)
        self.season = self.t % 12
        self.days = np.array([np.busday_count(f"{t // 12}-{t % 12 + 1:02d}-01", f"{(t + 1) // 12}-{(t + 1) % 12 + 1:02d}-01") for t in self.t]) / 21

    def hazard(self, p: np.ndarray, columns: np.ndarray) -> np.ndarray:
        q, s = np.exp(np.r_[p[9:12], 0, p[12:14]])[self.size][:, None], np.exp(np.r_[p[14:17], 0, p[17:19]])[self.size][:, None]
        x, age, days = self.x[:, columns], self.age[:, columns], self.days[columns]
        turnover = (np.exp(p[0]) * s * (1 + p[2] * np.cos(2 * np.pi * (self.season[columns] - p[3]) / 12))
                    * np.minimum(1, age / np.exp(p[4])) * np.exp(p[1] * np.minimum(x, 0)) * days)
        refi = np.exp(p[5]) * q / (1 + np.exp(-(x - p[6]) / np.exp(p[7]))) * np.minimum(1, age / np.exp(p[8])) * days
        return np.clip(1 - (1 - np.clip(turnover, 0, .9)) * (1 - np.clip(refi, 0, .9)), 1e-7, .95)

    def loss(self, p: np.ndarray, columns: np.ndarray) -> float:
        """Negative log likelihood in thousands."""
        h, n, e = self.hazard(p, columns), self.n[:, columns], self.e[:, columns]
        return float(-(e * np.log(h) + (n - e) * np.log1p(-h)).sum() / 1000)


def fit_shape(sample: Sample) -> np.ndarray:
    every = np.arange(len(sample.t))
    return minimize(lambda p: sample.loss(p, every) + 1e-3 * np.sum((p - START) ** 2), START, method="L-BFGS-B",
                    bounds=BOUNDS, options=dict(maxiter=300, maxfun=20000)).x


def fit_multipliers(sample: Sample, shape: np.ndarray, first: int) -> dict[str, float]:
    """kT and kR on the 12 months that start at `first`, shape fixed."""
    columns = np.flatnonzero((sample.t >= first) & (sample.t < first + 12))
    shift = np.zeros(19)

    def loss(k: np.ndarray) -> float:
        shift[0], shift[5] = k
        return sample.loss(shape + shift, columns)

    k = minimize(loss, [0, -.3], method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-4)).x
    return {"turnover": round(float(np.exp(k[0])), 4), "refi": round(float(np.exp(k[1])), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shape", action="store_true", help="re-estimate the long-run curve")
    parser.add_argument("--cohorts", action="store_true", help="rebuild the cohort counts from the raw files")
    args = parser.parse_args()
    if args.cohorts:
        for y in YEARS:
            build_cohorts(y)
    out = load_parameters()
    for lag in LAGS:
        sample = Sample(lag)
        if args.shape:
            out["shape"][str(lag)] = fit_shape(sample).tolist()
        shape = np.array(out["shape"][str(lag)])
        out["multipliers_by_lag"][str(lag)] = fit_multipliers(sample, shape, 2024 * 12 + 9)
        out["loss"][str(lag)] = round(1000 * sample.loss(shape, np.arange(len(sample.t))), 1)
        if lag == 1:
            out["multipliers"] = {f"{y}-10": fit_multipliers(sample, shape, y * 12 + 9) for y in range(2018, 2025)}
    PARAMETERS.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "shape"}, indent=1))


if __name__ == "__main__":
    main()
