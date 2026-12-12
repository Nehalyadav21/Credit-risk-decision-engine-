"""Build everything: SQL extract -> model -> cutoff -> scenarios -> SHAP -> PSI.

Run:  python -m engine.build
Writes model + metrics to artifacts/ and Tableau-ready extracts to tableau/.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd

from . import db
from .config import ARTIFACTS, LGD, SCENARIOS, TABLEAU_DIR
from .drift import drift_report
from .economics import best_cutoff, cutoff_curve, portfolio_summary
from .features import add_features
from .explain import Explainer, reason_text, reasons
from .model import (calibration_table, evaluate, predict_pd, roc_points, split,
                    train_and_select)
from .scenarios import scenario_pd


def run(verbose: bool = True) -> dict:
    t0 = time.time()
    log = print if verbose else (lambda *a, **k: None)
    ARTIFACTS.mkdir(exist_ok=True)
    TABLEAU_DIR.mkdir(exist_ok=True)

    log("1/6 SQL: loading raw file, running quality checks, extracting model table")
    db.build_database()
    quality = db.quality_report()
    raw_rows = int(quality["total_rows"].iloc[0])
    df = db.load_model_extract()

    log("2/6 Training PD models")
    train, valid, holdout = split(df)
    best, model, comparison = train_and_select(train, valid)
    p_train = predict_pd(model, train)
    p_valid = predict_pd(model, valid)
    p_hold = predict_pd(model, holdout)
    holdout_metrics = evaluate(holdout["bad_loan"], p_hold)

    log("3/6 Choosing the profit-maximising cutoff on validation")
    curve_valid = cutoff_curve(valid, p_valid)
    cutoff = best_cutoff(curve_valid)
    curve_hold = cutoff_curve(holdout, p_hold)

    log("4/6 Running scenarios on holdout")
    scenarios, scenario_pds = {}, {}
    for name, spec in SCENARIOS.items():
        stressed, p, lgd = scenario_pd(model, holdout, name)
        scenario_pds[name] = (stressed, p)
        s = portfolio_summary(stressed, p, cutoff, lgd)
        s.update({"scenario": name, "label": spec["label"], "description": spec["description"]})
        scenarios[name] = s

    log("5/6 SHAP reason codes for every holdout decision")
    explainer = Explainer(model, train)
    contrib = explainer.contributions(holdout)
    approved = p_hold < cutoff
    feat = add_features(holdout)
    reason_lists = [reasons(row, contrib.iloc[i], bool(approved[i]))
                    for i, (_, row) in enumerate(feat.iterrows())]
    global_importance = contrib.abs().mean().sort_values(ascending=False)

    log("6/6 PSI drift monitoring")
    batches = {
        "holdout": (holdout, p_hold),
        "recession_applicants (simulated)": scenario_pds["recession"],
        "rate_plus_2_applicants (simulated)": scenario_pds["rate_plus_2"],
    }
    psi_frames, bin_frames = [], []
    for batch, (bdf, bp) in batches.items():
        s, b = drift_report(train, p_train, bdf, bp, batch)
        psi_frames.append(s)
        bin_frames.append(b)
    psi = pd.concat(psi_frames, ignore_index=True)
    psi_bins = pd.concat(bin_frames, ignore_index=True)

    # ---- persist -------------------------------------------------------------
    joblib.dump(model, ARTIFACTS / "pd_model.joblib")
    holdout.to_csv(ARTIFACTS / "holdout.csv", index=False)
    train.sample(5000, random_state=0).to_csv(ARTIFACTS / "train_sample.csv", index=False)

    decisions = holdout[["loan_id", "loan_amnt", "term_months", "int_rate", "annual_inc", "dti",
                         "purpose", "home_ownership", "addr_state", "bad_loan"]].copy()
    decisions["pd"] = p_hold.round(4)
    decisions["decision"] = np.where(approved, "approve", "reject")
    decisions["reason_1"] = [r[0]["label"] if len(r) > 0 else "" for r in reason_lists]
    decisions["reason_2"] = [r[1]["label"] if len(r) > 1 else "" for r in reason_lists]
    decisions["reason_3"] = [r[2]["label"] if len(r) > 2 else "" for r in reason_lists]
    decisions["reasons"] = [reason_text(r) for r in reason_lists]
    for name, (_, p) in scenario_pds.items():
        if name != "base":
            decisions[f"pd_{name}"] = p.round(4)
            decisions[f"decision_{name}"] = np.where(p < cutoff, "approve", "reject")
    decisions.to_csv(ARTIFACTS / "decisions.csv", index=False)

    metrics = {
        "data": {"raw_loans": raw_rows, "model_loans": int(len(df)),
                 "excluded_by_quality_rules": raw_rows - int(len(df)),
                 "train": len(train), "validation": len(valid), "holdout": len(holdout),
                 "default_rate": round(float(df["bad_loan"].mean()), 4)},
        "quality_checks": quality.to_dict(orient="records"),
        "model_selected": best,
        "model_comparison": comparison,
        "holdout": holdout_metrics,
        "calibration_holdout": calibration_table(holdout["bad_loan"], p_hold),
        "roc_holdout": roc_points(holdout["bad_loan"], p_hold),
        "economics": {"lgd": LGD, "cutoff": cutoff, "cutoff_chosen_on": "validation"},
        "cutoff_curve_validation": curve_valid.round(4).to_dict(orient="records"),
        "cutoff_curve_holdout": curve_hold.round(4).to_dict(orient="records"),
        "scenarios": scenarios,
        "global_importance": [{"field": k, "mean_abs_shap": round(float(v), 4)}
                              for k, v in global_importance.items()],
        "shap_base_value": explainer.base_value,
        "psi": psi.to_dict(orient="records"),
        "build_seconds": round(time.time() - t0, 1),
    }
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # ---- Tableau extracts ------------------------------------------------------
    decisions.to_csv(TABLEAU_DIR / "decisions.csv", index=False)
    pd.DataFrame(scenarios.values()).to_csv(TABLEAU_DIR / "scenarios.csv", index=False)
    curve_hold.to_csv(TABLEAU_DIR / "cutoff_curve.csv", index=False)
    psi.to_csv(TABLEAU_DIR / "psi_summary.csv", index=False)
    psi_bins.to_csv(TABLEAU_DIR / "psi_bins.csv", index=False)
    pd.DataFrame(metrics["calibration_holdout"]).to_csv(TABLEAU_DIR / "calibration.csv", index=False)

    base = scenarios["base"]
    log(f"\nModel: {best} | holdout AUC {holdout_metrics['auc']:.3f} (Gini {holdout_metrics['gini']:.3f}) "
        f"on {len(holdout):,} loans; {len(df):,} loans after quality rules")
    log(f"Cutoff: approve when PD < {cutoff:.3f}")
    for s in scenarios.values():
        log(f"  {s['label']:<18} approval {s['approval_rate']:.1%} | expected loss cut "
            f"{s['expected_loss_reduction']:.1%} vs approving everyone")
    log(f"Built in {metrics['build_seconds']}s")
    return metrics


if __name__ == "__main__":
    run()
