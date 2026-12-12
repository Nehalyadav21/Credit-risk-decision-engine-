"""SHAP reason codes for each approve / reject decision.

SHAP runs on the model's one-hot encoded inputs; contributions are summed back
to the original applicant fields so a reason reads "debt-to-income ratio", not
"addr_state_CA".
"""
import numpy as np
import pandas as pd
import shap

from .features import CATEGORICAL, FEATURES, LABELS, NUMERIC, add_features


class Explainer:
    def __init__(self, model, background: pd.DataFrame, n_background: int = 100, seed: int = 0):
        self.model = model
        self.prep = model.named_steps["prep"]
        self.clf = model.named_steps["clf"]
        self.columns = list(self.prep.get_feature_names_out())
        self.groups = self._group_columns()
        bg = self.prep.transform(add_features(background)[FEATURES].sample(
            min(n_background, len(background)), random_state=seed))
        if hasattr(self.clf, "coef_"):
            self.explainer = shap.LinearExplainer(self.clf, bg)
        else:
            # Path-dependent TreeSHAP: exact (contributions sum to the model's
            # log-odds) and needs no background sample.
            self.explainer = shap.TreeExplainer(self.clf)

    def _group_columns(self) -> np.ndarray:
        """Map each transformed column back to its source applicant field."""
        groups = []
        for col in self.columns:
            if col.startswith("missingindicator_"):
                groups.append(col.replace("missingindicator_", ""))
                continue
            src = next((c for c in NUMERIC if col == c), None)
            if src is None:
                src = next(c for c in CATEGORICAL if col.startswith(c + "_"))
            groups.append(src)
        return np.array(groups)

    @property
    def base_value(self) -> float:
        return float(np.ravel(self.explainer.expected_value)[0])

    def contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-loan SHAP values (log-odds of default), one column per applicant field."""
        X = self.prep.transform(add_features(df)[FEATURES])
        sv = self.explainer.shap_values(X)
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[..., 1]
        out = pd.DataFrame(sv, columns=self.columns)
        return out.T.groupby(self.groups).sum().T[[f for f in FEATURES if f in set(self.groups)]]


def _value_text(field: str, r: pd.Series) -> str:
    """`r` must already carry the derived features (see add_features)."""
    fmt = {
        "loan_amnt": lambda v: f"${v:,.0f}", "int_rate": lambda v: f"{v:.2f}%",
        "term_months": lambda v: f"{int(v)} months", "dti": lambda v: f"{v:.1f}%",
        "revol_util": lambda v: f"{v:.0f}%", "log_annual_inc": lambda v: f"${np.exp(v):,.0f}",
        "installment": lambda v: f"${v:,.0f}/month", "loan_to_income": lambda v: f"{v:.0%} of income",
        "installment_to_income": lambda v: f"{v:.0%} of income",
        "emp_length": lambda v: "unknown" if pd.isna(v) else f"{int(v)} years",
        "longest_credit_length": lambda v: f"{int(v)} years", "delinq_2yrs": lambda v: f"{int(v)}",
        "total_acc": lambda v: f"{int(v)}",
    }
    v = r[field]
    try:
        return fmt[field](float(v)) if field in fmt else str(v).replace("_", " ")
    except (TypeError, ValueError):
        return str(v)


def reasons(row: pd.Series, contrib: pd.Series, approved: bool, k: int = 3) -> list[dict]:
    """Top-k fields pushing PD up (for a reject) or down (for an approval).
    `row` is one applicant; derived features are added if missing."""
    if "installment_to_income" not in row.index:
        row = add_features(pd.DataFrame([row]).infer_objects()).iloc[0]
    ordered = contrib.sort_values(ascending=approved)
    picked = ordered[ordered < 0] if approved else ordered[ordered > 0]
    out = []
    for field, val in picked.head(k).items():
        out.append({
            "field": field,
            "label": LABELS.get(field, field),
            "value": _value_text(field, row),
            "impact": round(float(val), 4),
            "direction": "lowers risk" if val < 0 else "raises risk",
        })
    return out


def reason_text(rs: list[dict]) -> str:
    return "; ".join(f"{r['label']} ({r['value']}) {r['direction']}" for r in rs)
