"""Loan-level profit, expected loss, and the profit-maximising PD cutoff."""
import numpy as np
import pandas as pd

from .config import INTEREST_REALISATION, LGD
from .features import installment


def scheduled_interest(df: pd.DataFrame) -> np.ndarray:
    """Interest a good loan is expected to earn: scheduled interest
    (instalment x months - principal) x the prepayment realisation factor."""
    inst = installment(df["loan_amnt"], df["int_rate"], df["term_months"])
    return INTEREST_REALISATION * (inst * df["term_months"].values - df["loan_amnt"].values)


def realised_profit(df: pd.DataFrame, lgd: float = LGD) -> np.ndarray:
    """Profit on each loan given its actual outcome."""
    interest = scheduled_interest(df)
    loss = lgd * df["loan_amnt"].values
    return np.where(df["bad_loan"].values == 1, -loss, interest)


def expected_loss(df: pd.DataFrame, pd_: np.ndarray, lgd: float = LGD) -> np.ndarray:
    """EL = PD x LGD x EAD, with EAD = amount lent."""
    return pd_ * lgd * df["loan_amnt"].values


def expected_profit(df: pd.DataFrame, pd_: np.ndarray, lgd: float = LGD) -> np.ndarray:
    return (1 - pd_) * scheduled_interest(df) - expected_loss(df, pd_, lgd)


def cutoff_curve(df: pd.DataFrame, pd_: np.ndarray, lgd: float = LGD, grid=None) -> pd.DataFrame:
    """Approve when PD < cutoff. For each cutoff: approval rate, realised profit,
    expected loss and default rate among approved loans."""
    if grid is None:
        grid = np.round(np.arange(0.02, 0.61, 0.005), 3)
    profit = realised_profit(df, lgd)
    el = expected_loss(df, pd_, lgd)
    y = df["bad_loan"].values
    amt = df["loan_amnt"].values
    rows = []
    for c in grid:
        a = pd_ < c
        rows.append({
            "cutoff": float(c),
            "approval_rate": float(a.mean()),
            "realised_profit": float(profit[a].sum()),
            "expected_loss": float(el[a].sum()),
            "approved_volume": float(amt[a].sum()),
            "bad_rate_approved": float(y[a].mean()) if a.any() else 0.0,
        })
    return pd.DataFrame(rows)


def best_cutoff(curve: pd.DataFrame) -> float:
    return float(curve.loc[curve["realised_profit"].idxmax(), "cutoff"])


def portfolio_summary(df: pd.DataFrame, pd_: np.ndarray, cutoff: float, lgd: float = LGD) -> dict:
    """Decisions at `cutoff` vs. approving every applicant."""
    a = pd_ < cutoff
    el = expected_loss(df, pd_, lgd)
    ep = expected_profit(df, pd_, lgd)
    out = {
        "cutoff": round(cutoff, 4),
        "applicants": int(len(df)),
        "approved": int(a.sum()),
        "approval_rate": round(float(a.mean()), 4),
        "mean_pd_all": round(float(pd_.mean()), 4),
        "mean_pd_approved": round(float(pd_[a].mean()), 4),
        "expected_loss_all": round(float(el.sum()), 2),
        "expected_loss_approved": round(float(el[a].sum()), 2),
        "expected_loss_reduction": round(float(1 - el[a].sum() / el.sum()), 4),
        "expected_loss_rate_approved": round(float(el[a].sum() / df["loan_amnt"].values[a].sum()), 4),
        "expected_profit_all": round(float(ep.sum()), 2),
        "expected_profit_approved": round(float(ep[a].sum()), 2),
        "approved_volume": round(float(df["loan_amnt"].values[a].sum()), 2),
        "lgd": lgd,
    }
    if "bad_loan" in df:
        prof = realised_profit(df, lgd)
        y = df["bad_loan"].values
        out.update({
            "actual_bad_rate_all": round(float(y.mean()), 4),
            "actual_bad_rate_approved": round(float(y[a].mean()), 4),
            "realised_profit_all": round(float(prof.sum()), 2),
            "realised_profit_approved": round(float(prof[a].sum()), 2),
        })
    return out
