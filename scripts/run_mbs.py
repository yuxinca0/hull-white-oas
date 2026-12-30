"""Agency MBS on the trade date: OAS of the FNCL 6.5 TBA and of pool CB8012, pay-up, risk and scenarios.

Writes results/mbs_pay_up.csv, mbs_risk.csv and mbs_scenarios.csv (model outputs only) and
private/mbs/results/mbs_vs_market.csv (market and Bloomberg values; not for publication).
Needs private/mbs/inputs.yaml.
"""

import pandas as pd

from hwoas.curve.sofr_curve import formal_inputs
from hwoas.mbs.inputs import PRIVATE, SEEDS, load_setup, read_inputs
from hwoas.mbs.risk import moved_curve, parallel_move, risk_curves, risk_once, scenarios_once, steepener, with_base
from hwoas.mbs.valuation import Estimate, parallel, pay_up_once
from hwoas.study import RES

MOVES = (-100, -50, -25, 25, 50, 100)
COLUMNS = ["tba_price_change", "pool_price_change", "pay_up_change_32nds", "tba_cpr_1y", "pool_cpr_1y", "tba_wal", "pool_wal"]


def repeat(function, *arguments) -> list:
    """One call per randomization, in parallel."""
    return parallel(function, *([a] * len(SEEDS) for a in arguments), SEEDS)


def pay_up_table(setup) -> pd.DataFrame:
    names = ["tba_oas_bp", "pool_oas_bp", "oas_gap_bp", "pay_up_32nds"]
    rows = [Estimate.of(v) for v in zip(*repeat(pay_up_once, setup))]
    return pd.DataFrame({"measure": names, "value": [r.mean for r in rows], "standard_error": [r.se for r in rows]})


def risk_table(setup, inputs) -> pd.DataFrame:
    runs = repeat(risk_once, setup, risk_curves(inputs))
    rows = []
    for name in runs[0]:
        tba, pool = (Estimate.of([r[name][i] for r in runs]) for i in (0, 1))
        rows.append([name, tba.mean, tba.se, pool.mean, pool.se])
    table = pd.DataFrame(rows, columns=["measure", "tba", "tba_se", "pool", "pool_se"]).set_index("measure")
    dv01 = table.loc["duration", ["tba", "pool"]] * table.loc["dirty_price", ["tba", "pool"]]
    table = table.drop(index="dirty_price")
    table.loc["tba_face_per_pool_face"] = [float("nan"), float("nan"), dv01["pool"] / dv01["tba"], float("nan")]
    return table.reset_index()


def scenario_table(setup, inputs) -> pd.DataFrame:
    curves = {f"rates {bp:+d} bp": moved_curve(inputs, parallel_move(bp)) for bp in MOVES}
    curves |= {f"2s10s {bp:+d} bp": moved_curve(inputs, steepener(bp)) for bp in (-25, 25)}
    runs = repeat(scenarios_once, setup, curves)
    return pd.DataFrame([[name, *(sum(r[name][j] for r in runs) / len(runs) for j in range(len(COLUMNS)))] for name in runs[0]],
                        columns=["scenario", *COLUMNS])


def market_table(setup, pay_up: pd.DataFrame, risk: pd.DataFrame, scenarios: pd.DataFrame) -> pd.DataFrame:
    """Model against the market and against Bloomberg OAS1."""
    bbg, v, r = read_inputs()["bloomberg"], pay_up.set_index("measure")["value"], risk.set_index("measure")
    base = scenarios.set_index("scenario").loc["base"]
    market_pay_up = 32 * (setup.pool.price - setup.tba.price)
    rows = [("pay-up, 1/32", v["pay_up_32nds"], 32 * (bbg["pool"]["model_price"] - bbg["tba"]["model_price"]), market_pay_up),
            ("model minus market pay-up, 1/32", v["pay_up_32nds"] - market_pay_up, 32 * (bbg["pool"]["model_price"] - setup.pool.price), 0.0),
            ("TBA OAS, bp", v["tba_oas_bp"], bbg["tba"]["oas_bp"], None), ("OAS gap, bp", v["oas_gap_bp"], bbg["oas_gap_bp"], None)]
    for name in ("tba", "pool"):
        rows += [(f"{name} duration", r.loc["duration", name], bbg[name]["duration"], None),
                 (f"{name} convexity", r.loc["convexity", name], bbg[name]["convexity"], None),
                 (f"{name} CPR first year", base[f"{name}_cpr_1y"], bbg[name]["cpr_1y"], None)]
    return pd.DataFrame(rows, columns=["measure", "model", "bloomberg_oas1", "market"])


def main() -> None:
    setup, inputs = with_base(load_setup()), formal_inputs()
    print(f"a = {setup.a:.4f}, sigma = {1e4 * setup.sigma:.2f} bp")
    pay_up, risk, scenarios = pay_up_table(setup), risk_table(setup, inputs), scenario_table(setup, inputs)
    market = market_table(setup, pay_up, risk, scenarios)
    pay_up.to_csv(RES / "mbs_pay_up.csv", index=False, float_format="%.4f")
    risk.to_csv(RES / "mbs_risk.csv", index=False, float_format="%.4f")
    scenarios.to_csv(RES / "mbs_scenarios.csv", index=False, float_format="%.4f")
    (PRIVATE / "results").mkdir(exist_ok=True)
    market.to_csv(PRIVATE / "results" / "mbs_vs_market.csv", index=False, float_format="%.4f")
    for table in (pay_up, risk, scenarios, market):
        print(table.round(3).to_string(index=False), end="\n\n")


if __name__ == "__main__":
    main()
