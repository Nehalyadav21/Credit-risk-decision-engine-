"""Probability-of-default model: logistic-regression baseline vs. gradient boosting,
selected on validation AUC and reported on an untouched holdout."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import HOLDOUT_SHARE, RANDOM_STATE, VALID_SHARE
from .features import CATEGORICAL, FEATURES, NUMERIC, add_features

TARGET = "bad_loan"


def split(df: pd.DataFrame):
    train_valid, holdout = train_test_split(df, test_size=HOLDOUT_SHARE, stratify=df[TARGET],
                                            random_state=RANDOM_STATE)
    train, valid = train_test_split(train_valid, test_size=VALID_SHARE / (1 - HOLDOUT_SHARE),
                                    stratify=train_valid[TARGET], random_state=RANDOM_STATE)
    return train.reset_index(drop=True), valid.reset_index(drop=True), holdout.reset_index(drop=True)


def _preprocessor(scale: bool) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200,
                              sparse_output=False), CATEGORICAL),
    ], verbose_feature_names_out=False)


def candidate_models() -> dict:
    return {
        "logistic_regression": Pipeline([
            ("prep", _preprocessor(scale=True)),
            ("clf", LogisticRegression(max_iter=2000, C=0.5)),
        ]),
        "gradient_boosting": Pipeline([
            ("prep", _preprocessor(scale=False)),
            ("clf", HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=100,
                l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                random_state=RANDOM_STATE)),
        ]),
    }


def gini(auc: float) -> float:
    return 2 * auc - 1


def ks_stat(y, p) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def evaluate(y, p) -> dict:
    auc = roc_auc_score(y, p)
    return {"auc": round(float(auc), 4), "gini": round(float(gini(auc)), 4),
            "ks": round(ks_stat(y, p), 4), "brier": round(float(brier_score_loss(y, p)), 4),
            "mean_pd": round(float(np.mean(p)), 4), "default_rate": round(float(np.mean(y)), 4)}


def train_and_select(train: pd.DataFrame, valid: pd.DataFrame):
    Xtr, ytr = add_features(train)[FEATURES], train[TARGET]
    Xva, yva = add_features(valid)[FEATURES], valid[TARGET]
    results, fitted = {}, {}
    for name, model in candidate_models().items():
        model.fit(Xtr, ytr)
        fitted[name] = model
        results[name] = {"train": evaluate(ytr, model.predict_proba(Xtr)[:, 1]),
                         "validation": evaluate(yva, model.predict_proba(Xva)[:, 1])}
    best = max(results, key=lambda n: results[n]["validation"]["auc"])
    return best, fitted[best], results


def predict_pd(model, df: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(add_features(df)[FEATURES])[:, 1]


def calibration_table(y, p, bins: int = 10) -> list[dict]:
    d = pd.DataFrame({"y": y, "p": p})
    d["band"] = pd.qcut(d["p"], bins, labels=False, duplicates="drop") + 1
    g = d.groupby("band").agg(loans=("y", "size"), mean_pd=("p", "mean"), default_rate=("y", "mean"),
                              min_pd=("p", "min"), max_pd=("p", "max")).reset_index()
    return g.round(4).to_dict(orient="records")


def roc_points(y, p, n: int = 60) -> list[dict]:
    fpr, tpr, _ = roc_curve(y, p)
    idx = np.unique(np.linspace(0, len(fpr) - 1, n).astype(int))
    return [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in idx]
