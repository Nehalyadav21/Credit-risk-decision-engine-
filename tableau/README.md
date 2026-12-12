# Tableau extracts

`python -m engine.build` writes these CSVs. Connect Tableau (Desktop or the free Tableau Public)
to this folder as a text-file data source.

| File | Grain | Use it for |
|---|---|---|
| `psi_summary.csv` | batch × variable | Drift heatmap: Rows = `variable`, Columns = `batch`, Colour = `psi` (thresholds 0.10 / 0.25), Label = `status` |
| `psi_bins.csv` | batch × variable × bin | Distribution drill-down: `baseline_pct` vs `current_pct` side-by-side bars, filter on `variable` |
| `scenarios.csv` | scenario | Approval rate, expected-loss reduction and expected profit per scenario |
| `cutoff_curve.csv` | cutoff | Profit / approval / expected-loss trade-off line chart with a reference line at the chosen cutoff |
| `decisions.csv` | loan | Every holdout decision with PD, top-3 SHAP reasons and the decision under each scenario |
| `calibration.csv` | risk decile | Predicted PD vs actual default rate |

## Suggested "Model monitoring" dashboard

1. **PSI heatmap** (`psi_summary`): highlight table, colour by `psi` with a stepped palette
   (green < 0.10, amber 0.10-0.25, red > 0.25).
2. **Score distribution** (`psi_bins`, filter `variable = pd_score`): baseline vs current share per bin.
3. **Reason-code mix** (`decisions`): count of loans by `reason_1`, split by `decision`.
4. **Scenario tiles** (`scenarios`): approval rate and expected-loss reduction per scenario.

Batches: `holdout` is real unseen data (expected to be stable). The two `(simulated)` batches are
the scenario-stressed applicant pools, used to show the monitor raising alerts.
