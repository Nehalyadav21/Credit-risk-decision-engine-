"""Feature engineering. Derived features are recomputed from raw inputs, so a
scenario that changes a raw input (rate, income) flows through consistently."""
import numpy as np
import pandas as pd

NUMERIC = [
    "loan_amnt", "term_months", "int_rate", "emp_length", "log_annual_inc", "dti",
    "delinq_2yrs", "revol_util", "total_acc", "longest_credit_length",
    "installment", "loan_to_income", "installment_to_income",
]
CATEGORICAL = ["home_ownership", "purpose", "addr_state", "verification_status"]
FEATURES = NUMERIC + CATEGORICAL

# Plain-English names used in decision reasons and by the assistant.
LABELS = {
    "loan_amnt": "loan amount", "term_months": "loan term", "int_rate": "interest rate",
    "emp_length": "employment length", "log_annual_inc": "annual income", "dti": "debt-to-income ratio",
    "delinq_2yrs": "delinquencies in the last 2 years", "revol_util": "revolving credit utilisation",
    "total_acc": "number of credit accounts", "longest_credit_length": "length of credit history",
    "installment": "monthly instalment", "loan_to_income": "loan size relative to income",
    "installment_to_income": "instalment relative to income", "home_ownership": "home ownership",
    "purpose": "loan purpose", "addr_state": "state", "verification_status": "income verification",
}


def installment(principal, annual_rate_pct, months):
    r = np.asarray(annual_rate_pct, dtype=float) / 1200.0
    n = np.asarray(months, dtype=float)
    p = np.asarray(principal, dtype=float)
    return p * r / (1 - (1 + r) ** (-n))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["installment"] = installment(out["loan_amnt"], out["int_rate"], out["term_months"])
    out["log_annual_inc"] = np.log(out["annual_inc"])
    out["loan_to_income"] = out["loan_amnt"] / out["annual_inc"]
    out["installment_to_income"] = out["installment"] * 12 / out["annual_inc"]
    return out
