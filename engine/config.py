"""Every business assumption lives here, so it can be defended and changed in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "lending_club_loans.csv"
DB_PATH = ROOT / "data" / "lending.db"
SQL_DIR = ROOT / "sql"
ARTIFACTS = ROOT / "artifacts"
TABLEAU_DIR = ROOT / "tableau"

RANDOM_STATE = 42
# Train / validation / holdout. The cutoff is chosen on validation; every
# number we report is measured on the holdout, which nothing was tuned on.
VALID_SHARE = 0.20
HOLDOUT_SHARE = 0.20

# --- Loan economics ----------------------------------------------------------
# Loss on a defaulted loan as a share of the amount lent (net of what was
# repaid before default and recoveries). Lending Club charge-offs typically
# lose roughly half to two-thirds of principal; 60% is the base assumption.
LGD = 0.60
# A good loan earns its scheduled interest (instalment x term - principal) times
# this realisation factor. Most Lending Club borrowers prepay, so a fully paid
# loan collects well under its full scheduled interest; 65% is the assumption.
INTEREST_REALISATION = 0.65

# --- Scenarios ---------------------------------------------------------------
SCENARIOS = {
    "base": {
        "label": "Base case",
        "description": "Applicants as observed; model PDs unchanged.",
    },
    "recession": {
        "label": "Recession",
        "description": ("Incomes fall 15%, card utilisation rises 10 points, LGD rises to 70%, "
                        "and a macro overlay raises default odds by 40% on top of the re-scored PD."),
        "income_mult": 0.85,
        "revol_util_add": 10.0,
        "odds_mult": 1.40,
        "lgd": 0.70,
    },
    "rate_plus_2": {
        "label": "+2% interest rate",
        "description": ("Every loan's rate rises 2 points: instalments and DTI are recomputed, the "
                        "model re-scores PD, and good loans earn the higher interest."),
        "rate_add": 2.0,
    },
}

# --- Drift monitoring ----------------------------------------------------------
PSI_BINS = 10
PSI_WARN = 0.10     # 0.10-0.25: monitor
PSI_ALERT = 0.25    # > 0.25: significant shift, investigate / retrain

# --- Gemini assistant ------------------------------------------------------------
GEMINI_MODEL = "gemini-2.5-flash"
