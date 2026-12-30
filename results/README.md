# Results

Every CSV file here is written by a script; none is edited by hand. `validation.md` lists the checks and is filled in by hand. The headline numbers are in `oas_deep_dive.csv`, `risk_deep_dive.csv` and `pricing_estimates.csv`.

**Headline** (`python run_all.py`)

| File | Written by | Method |
|---|---|---|
| `hw_calibration.csv`, `oas_deep_dive.csv`, `risk_deep_dive.csv`, `price_vs_shift.csv`, `oas_sensitivity.csv`, `pde_convergence.csv` | `scripts/run_callable.py` | [OAS](../docs/methodology.md#oas-definition-benchmark-and-spread-decomposition), [PDE solver](../docs/methodology.md#crank-nicolson-pde-solver) |
| `duration_comparison.csv` | `scripts/duration_comparison.py` | [Duration](../docs/methodology.md#duration-street-convention-vs-model) |
| `pricing_estimates.csv`, `pricing_comparables.csv`, `pricing_leave_one_out.csv`, `pricing_price_gap.csv`, `pricing_challenges.csv` | `scripts/pricing_analysis.py` | [Price from comparable bonds](../docs/methodology.md#pricing-from-comparable-bonds) |

**Peers, hedge and figures** (`python run_all.py --all`)

| File | Written by | Method |
|---|---|---|
| `peer_oas.csv` | `scripts/peer_oas.py` | [Peer relative value](../docs/methodology.md#peer-relative-value) |
| `ranking_robustness.csv`, `relative_value.csv`, `switch_analysis.csv`, `swaption_sigma.csv`, `hedge_deep_dive.csv`, `hedged_pnl.csv` | `scripts/investor_analysis.py` | [Investor analysis](../docs/methodology.md#investor-analysis-ranking-relative-value-and-hedge) |
| `call_boundary.csv`, `oas_vs_sigma.csv`, `pde_convergence_ablation.csv` | `scripts/make_figures.py` | [Call decision](../docs/methodology.md#call-decision-and-notice-period), [PDE solver](../docs/methodology.md#crank-nicolson-pde-solver) |

**Agency MBS** (`python run_all.py --mbs`; needs the licensed inputs in `private/mbs/`)

| File | Written by | Method |
|---|---|---|
| `mbs_pay_up.csv`, `mbs_risk.csv`, `mbs_scenarios.csv` | `scripts/run_mbs.py` | [Mortgage pass-through OAS](../docs/methodology.md#part-iv-mortgage-pass-through-oas) |
| `mbs_assumptions.csv`, `mbs_convergence.csv`, `mbs_rate_checks.csv` | `scripts/checks/mbs_checks.py` | [Mortgage pass-through OAS](../docs/methodology.md#part-iv-mortgage-pass-through-oas) |

These files hold model outputs only. Comparisons with market prices are written to `private/mbs/results/`, which is not in the repository.

**Checks and alternative methods** (`python run_all.py --all`)

| File | Written by | Method |
|---|---|---|
| `interpolation_comparison.csv`, `cutoff_sensitivity.csv` | `scripts/checks/compare_interpolation.py` | [Interpolation](../docs/methodology.md#13-interpolation) |
| `short_end_comparison.csv`, `short_end_held_out.csv`, `short_end_futures.csv`, `short_end_selection.csv` | `scripts/checks/compare_short_end.py` | [Bootstrap](../docs/methodology.md#12-bootstrap) |
| `mean_reversion.csv`, `mean_reversion_fit.csv`, `vol_level.csv` | `scripts/checks/mean_reversion.py` | [Calibration](../docs/methodology.md#part-ii-hull-white-model-and-calibration) |
| `calibration_alternatives.csv`, `sigma_t.csv`, `quadrature_check.csv` | `scripts/checks/calibration_alternatives.py` | [Calibration](../docs/methodology.md#part-ii-hull-white-model-and-calibration) |
| `oas_grid_convergence.csv`, `numerical_checks.csv`, `oas_error_budget.csv` | `scripts/checks/oas_error_budget.py` | [PDE solver](../docs/methodology.md#crank-nicolson-pde-solver) |
| `pde_boundary.csv`, `pde_jump_nodes.csv`, `pde_kink_repairs.csv`, `pde_method_comparison.csv`, `notice_calibration.csv`, `call_behaviour.csv` | `scripts/checks/pde_checks.py` | [PDE solver](../docs/methodology.md#crank-nicolson-pde-solver), [Call decision](../docs/methodology.md#call-decision-and-notice-period) |
| `oas_definition.csv`, `oas_monotonicity.csv`, `oas_benchmark.csv`, `curve_timing.csv`, `oas_timing.csv`, `oas_uncertainty.csv` | `scripts/checks/oas_checks.py` | [OAS](../docs/methodology.md#oas-definition-benchmark-and-spread-decomposition) |
| `duration_checks.csv`, `duration_backtest.csv`, `hedge_curve_moves.csv`, `hedge_buckets.csv`, `hedge_rebalancing.csv`, `hedge_overlay.csv` | `scripts/checks/hedge_checks.py` | [Duration and hedge checks](../docs/methodology.md#duration-and-hedge-checks) |
| `comparables_history.csv`, `comparables_loo_history.csv`, `comparables_assumptions.csv`, `comparables_subsets.csv` | `scripts/checks/comparables_checks.py` | [Checks of the price from comparables](../docs/methodology.md#checks-of-the-price-from-comparables) |
