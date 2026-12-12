"""Population Stability Index for scores and input features."""
import numpy as np
import pandas as pd

from .config import PSI_ALERT, PSI_BINS, PSI_WARN
from .features import CATEGORICAL, NUMERIC, add_features

EPS = 1e-4


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(expected, EPS, None)
    a = np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(base: pd.Series, new: pd.Series, bins: int = PSI_BINS) -> tuple[float, pd.DataFrame]:
    """Bins are deciles of the baseline; missing values get their own bin."""
    b, n = base.astype(float), new.astype(float)
    edges = np.unique(np.nanquantile(b.dropna(), np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf

    def dist(s):
        counts = pd.cut(s.dropna(), edges, include_lowest=True).value_counts(sort=False).values
        counts = np.append(counts, s.isna().sum())
        return counts / len(s)

    eb, en = dist(b), dist(n)
    labels = [f"{edges[i]:.3g} to {edges[i + 1]:.3g}" for i in range(len(edges) - 1)] + ["missing"]
    table = pd.DataFrame({"bin": labels, "baseline_pct": eb, "current_pct": en})
    table = table[(table.baseline_pct > 0) | (table.current_pct > 0)]
    return _psi(table.baseline_pct.values, table.current_pct.values), table


def psi_categorical(base: pd.Series, new: pd.Series) -> tuple[float, pd.DataFrame]:
    eb = base.value_counts(normalize=True)
    en = new.value_counts(normalize=True)
    cats = eb.index.union(en.index)
    table = pd.DataFrame({"bin": cats, "baseline_pct": eb.reindex(cats, fill_value=0).values,
                          "current_pct": en.reindex(cats, fill_value=0).values})
    return _psi(table.baseline_pct.values, table.current_pct.values), table


def status(psi: float) -> str:
    return "alert" if psi > PSI_ALERT else "monitor" if psi > PSI_WARN else "stable"


def drift_report(base_df: pd.DataFrame, base_pd: np.ndarray, new_df: pd.DataFrame, new_pd: np.ndarray,
                 batch: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (summary: one row per variable, bins: distribution detail for charts)."""
    b, n = add_features(base_df), add_features(new_df)
    rows, bins = [], []
    score_psi, t = psi_numeric(pd.Series(base_pd), pd.Series(new_pd))
    rows.append({"batch": batch, "variable": "pd_score", "type": "score", "psi": score_psi})
    bins.append(t.assign(batch=batch, variable="pd_score"))
    for col in NUMERIC:
        v, t = psi_numeric(b[col], n[col])
        rows.append({"batch": batch, "variable": col, "type": "feature", "psi": v})
        bins.append(t.assign(batch=batch, variable=col))
    for col in CATEGORICAL:
        v, t = psi_categorical(b[col], n[col])
        rows.append({"batch": batch, "variable": col, "type": "feature", "psi": v})
        bins.append(t.assign(batch=batch, variable=col))
    summary = pd.DataFrame(rows)
    summary["psi"] = summary["psi"].round(4)
    summary["status"] = summary["psi"].map(status)
    return summary, pd.concat(bins, ignore_index=True)
