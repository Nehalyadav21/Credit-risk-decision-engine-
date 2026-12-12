"""CreditEngine: the single interface the Streamlit app and the Gemini assistant use.

Every method returns plain JSON-serialisable data computed from the trained model
and the holdout portfolio, so the assistant can only ever report model outputs.
"""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from .config import ARTIFACTS, LGD, PSI_ALERT, PSI_WARN, SCENARIOS
from .economics import cutoff_curve, portfolio_summary
from .explain import Explainer, reasons
from .features import LABELS, add_features
from .model import predict_pd
from .scenarios import scenario_pd

APPLICANT_DEFAULTS = {
    "loan_amnt": 12000, "term_months": 36, "int_rate": 13.0, "emp_length": 5,
    "home_ownership": "RENT", "annual_inc": 65000, "purpose": "debt_consolidation",
    "addr_state": "CA", "dti": 16.0, "delinq_2yrs": 0, "revol_util": 50.0, "total_acc": 22,
    "longest_credit_length": 14, "verification_status": "verified",
}


class CreditEngine:
    def __init__(self, artifacts=ARTIFACTS):
        self.metrics = json.loads((artifacts / "metrics.json").read_text())
        self.model = joblib.load(artifacts / "pd_model.joblib")
        self.holdout = pd.read_csv(artifacts / "holdout.csv")
        self.cutoff = float(self.metrics["economics"]["cutoff"])
        self._explainer = None
        self._train_sample = artifacts / "train_sample.csv"

    # ---- internals -------------------------------------------------------------
    @property
    def explainer(self) -> Explainer:
        if self._explainer is None:
            self._explainer = Explainer(self.model, pd.read_csv(self._train_sample))
        return self._explainer

    @lru_cache(maxsize=8)
    def _scenario(self, scenario: str):
        if scenario not in SCENARIOS:
            raise ValueError(f"Unknown scenario '{scenario}'. Options: {', '.join(SCENARIOS)}")
        return scenario_pd(self.model, self.holdout, scenario)

    def _cutoff(self, cutoff):
        c = self.cutoff if cutoff is None else float(cutoff)
        if not 0 < c < 1:
            raise ValueError("cutoff must be a probability between 0 and 1")
        return c

    # ---- tools -------------------------------------------------------------------
    def list_scenarios(self) -> dict:
        return {"scenarios": [{"name": k, "label": v["label"], "description": v["description"]}
                              for k, v in SCENARIOS.items()],
                "current_cutoff": self.cutoff}

    def model_summary(self) -> dict:
        m = self.metrics
        return {
            "model": m["model_selected"],
            "loans_in_model_data": m["data"]["model_loans"],
            "holdout_loans": m["data"]["holdout"],
            "default_rate": m["data"]["default_rate"],
            "holdout_auc": m["holdout"]["auc"], "holdout_gini": m["holdout"]["gini"],
            "holdout_ks": m["holdout"]["ks"],
            "validation_auc_by_model": {k: v["validation"]["auc"] for k, v in m["model_comparison"].items()},
            "cutoff": self.cutoff, "cutoff_rule": "approve when PD is below the cutoff",
            "cutoff_chosen_on": "validation set, maximising realised profit",
            "lgd": LGD,
            "top_risk_drivers": [LABELS.get(g["field"], g["field"]) for g in m["global_importance"][:5]],
        }

    def run_scenario(self, scenario: str = "base", cutoff: float | None = None) -> dict:
        stressed, p, lgd = self._scenario(scenario)
        out = portfolio_summary(stressed, p, self._cutoff(cutoff), lgd)
        out.update({"scenario": scenario, "label": SCENARIOS[scenario]["label"],
                    "description": SCENARIOS[scenario]["description"]})
        # Realised outcomes don't change under a hypothetical scenario; drop them
        # so nobody mistakes them for stressed results.
        if scenario != "base":
            for k in ("actual_bad_rate_all", "actual_bad_rate_approved",
                      "realised_profit_all", "realised_profit_approved"):
                out.pop(k, None)
        return out

    def compare_scenarios(self, cutoff: float | None = None) -> dict:
        keep = ["approval_rate", "mean_pd_approved", "expected_loss_approved", "expected_loss_reduction",
                "expected_loss_rate_approved", "expected_profit_approved", "approved_volume"]
        rows = []
        for name in SCENARIOS:
            r = self.run_scenario(name, cutoff)
            rows.append({"scenario": name, "label": r["label"], **{k: r[k] for k in keep}})
        return {"cutoff": self._cutoff(cutoff), "scenarios": rows}

    def evaluate_cutoff(self, cutoff: float, scenario: str = "base") -> dict:
        return self.run_scenario(scenario, cutoff)

    def cutoff_for_approval_rate(self, approval_rate: float, scenario: str = "base") -> dict:
        """Cutoff needed to approve a target share of applicants."""
        if approval_rate > 1:
            approval_rate = approval_rate / 100
        if not 0 < approval_rate <= 1:
            raise ValueError("approval_rate must be between 0 and 1")
        _, p, _ = self._scenario(scenario)
        c = float(np.quantile(p, approval_rate))
        c = min(max(c + 1e-9, 1e-6), 0.999999)
        out = self.run_scenario(scenario, c)
        out["target_approval_rate"] = approval_rate
        return out

    def profit_curve(self, scenario: str = "base") -> list[dict]:
        stressed, p, lgd = self._scenario(scenario)
        return cutoff_curve(stressed, p, lgd).round(4).to_dict(orient="records")

    def explain_loan(self, loan_id: int, scenario: str = "base", cutoff: float | None = None) -> dict:
        stressed, p, _ = self._scenario(scenario)
        idx = np.flatnonzero(stressed["loan_id"].values == int(loan_id))
        if not len(idx):
            raise ValueError(f"Loan {loan_id} is not in the holdout portfolio")
        i = int(idx[0])
        row = stressed.iloc[[i]]
        return self._decision(row, float(p[i]), self._cutoff(cutoff), scenario,
                              {"loan_id": int(loan_id), "actual_outcome":
                               "defaulted" if int(row["bad_loan"].iloc[0]) == 1 else "repaid"})

    def score_applicant(self, cutoff: float | None = None, **fields) -> dict:
        app = {**APPLICANT_DEFAULTS, **{k: v for k, v in fields.items() if v is not None}}
        row = pd.DataFrame([app])
        p = float(predict_pd(self.model, row)[0])
        return self._decision(row, p, self._cutoff(cutoff), "base", {"inputs": app})

    def _decision(self, row: pd.DataFrame, p: float, cutoff: float, scenario: str, extra: dict) -> dict:
        approved = p < cutoff
        contrib = self.explainer.contributions(row).iloc[0]
        feat = add_features(row).iloc[0]
        return {
            **extra, "scenario": scenario, "pd": round(p, 4), "cutoff": round(cutoff, 4),
            "decision": "approve" if approved else "reject",
            "reasons": reasons(feat, contrib, approved, k=3),
            "risk_raising_factors": reasons(feat, contrib, False, k=3),
            "risk_lowering_factors": reasons(feat, contrib, True, k=3),
        }

    def drift_summary(self, batch: str | None = None) -> dict:
        psi = pd.DataFrame(self.metrics["psi"])
        batches = list(psi["batch"].unique())
        if batch:
            match = [b for b in batches if b.startswith(batch)]
            if not match:
                raise ValueError(f"Unknown batch. Options: {', '.join(batches)}")
            psi = psi[psi["batch"] == match[0]]
        flagged = psi[psi["status"] != "stable"].sort_values("psi", ascending=False)
        return {
            "thresholds": {"monitor": PSI_WARN, "alert": PSI_ALERT}, "baseline": "training sample",
            "batches": [{"batch": b, "score_psi": float(psi[(psi.batch == b) & (psi.variable == "pd_score")]["psi"].iloc[0]),
                         "flagged": flagged[flagged.batch == b][["variable", "psi", "status"]].to_dict(orient="records")}
                        for b in psi["batch"].unique()],
        }


TOOL_NAMES = ["list_scenarios", "model_summary", "run_scenario", "compare_scenarios", "evaluate_cutoff",
              "cutoff_for_approval_rate", "explain_loan", "score_applicant", "drift_summary"]
