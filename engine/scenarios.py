"""Stress scenarios: transform applicant inputs, re-score PD, re-price economics."""
import numpy as np
import pandas as pd

from .config import LGD, SCENARIOS
from .features import installment
from .model import predict_pd


def apply_scenario(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict]:
    spec = SCENARIOS[name]
    out = df.copy()
    if "income_mult" in spec:
        old_inc = out["annual_inc"].copy()
        out["annual_inc"] = out["annual_inc"] * spec["income_mult"]
        # Same monthly debt on a smaller income -> higher DTI.
        out["dti"] = (out["dti"] * old_inc / out["annual_inc"]).clip(upper=60)
    if "revol_util_add" in spec:
        out["revol_util"] = (out["revol_util"] + spec["revol_util_add"]).clip(upper=120)
    if "rate_add" in spec:
        old_inst = installment(out["loan_amnt"], out["int_rate"], out["term_months"])
        out["int_rate"] = out["int_rate"] + spec["rate_add"]
        new_inst = installment(out["loan_amnt"], out["int_rate"], out["term_months"])
        # The higher instalment adds to the borrower's monthly debt.
        out["dti"] = (out["dti"] + (new_inst - old_inst) * 12 / out["annual_inc"] * 100).clip(upper=60)
    return out, spec


def scenario_pd(model, df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, np.ndarray, float]:
    """Returns (stressed inputs, PD, LGD) for a scenario."""
    stressed, spec = apply_scenario(df, name)
    p = predict_pd(model, stressed)
    if "odds_mult" in spec:
        odds = p / (1 - p) * spec["odds_mult"]
        p = odds / (1 + odds)
    return stressed, p, spec.get("lgd", LGD)
