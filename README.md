# Credit Risk Decision Engine with AI Assistant

A probability-of-default (PD) model on **163,987 Lending Club loans** that turns scores into
approve/reject decisions at a profit-maximising cutoff. It stress-tests that cutoff under recession and
+2% rate scenarios, explains every decision with SHAP reason codes, and monitors drift with PSI. A Gemini
assistant answers questions in plain English, and every number it gives is checked against model output.

**Stack:** Python (Pandas, Scikit-learn, SHAP), SQL (SQLite), Streamlit, Google Gemini API, Tableau extracts

![App](docs/app.png)

## Results (holdout, 32,787 loans the model never saw)

| | |
|---|---|
| Data | 163,987 loans → 163,935 after SQL quality rules; 18.3% default rate |
| Model | Gradient boosting (beat logistic regression on validation AUC 0.712 vs 0.707) |
| **Holdout AUC** | **0.701** (Gini 0.402, KS 0.294), well calibrated by decile |
| Cutoff | Approve when PD < **0.295**, chosen on validation to maximise realised profit |

| Scenario (same 0.295 cutoff) | Approval rate | Expected loss cut vs. approving all | Expected profit |
|---|---|---|---|
| **Base** | **83.3%** | **41.0%** | $16.1M |
| Recession | 63.3% | 64.3% | −$2.4M |
| +2% interest rate | 76.9% | 48.0% | $15.6M |

Top risk drivers (mean |SHAP|): interest rate, annual income, loan size relative to income, term, DTI.

## Run it

```bash
pip install -r requirements.txt
python -m engine.build                 # SQL → model → cutoff → scenarios → SHAP → PSI (~45 s)
pytest -q                              # 9 tests
streamlit run app/streamlit_app.py
```

For the Gemini assistant, set `GEMINI_API_KEY` (or paste a key in the sidebar). Without a key the assistant
runs in offline mode: a rule-based router calls the same tools and fills in answer templates.

## How it works

```
data/lending_club_loans.csv
  └─ sql/01_schema.sql          load into SQLite (data/lending.db)
  └─ sql/02_quality_checks.sql  14 checks → artifacts/quality_report.csv
  └─ sql/03_model_extract.sql   exclusions + cleaning → model_loans view
engine/
  features.py    derived features (instalment, loan/income, instalment/income), recomputed per scenario
  model.py       60/20/20 stratified split; logistic vs gradient boosting; AUC, Gini, KS, Brier, calibration
  economics.py   realised profit, expected loss (PD × LGD × EAD), profit-maximising cutoff
  scenarios.py   recession and +2% rate transforms → re-score → re-price
  explain.py     TreeSHAP reason codes, one-hot contributions summed back to applicant fields
  drift.py       PSI on score and every feature (decile bins from the training baseline)
  service.py     CreditEngine: the one API the app and the assistant both use
  build.py       runs everything, writes artifacts/ and tableau/
assistant/
  assistant.py   Gemini function calling over CreditEngine tools + offline router
  grounding.py   rejects any answer with a number not found in tool results
app/streamlit_app.py
tableau/         CSV extracts + guide for the drift dashboard
```

### Methodology notes

- **SQL quality checks** flag missing income/credit history, implausible incomes (> $1M), DTI and utilisation
  outliers, rare categories, invalid targets and duplicates. 52 loans are excluded. Missing employment
  length (3.5%) is kept and imputed with a missing flag.
- **No leakage:** the cutoff is tuned on validation. Every reported number is measured on the holdout.
- **Economics:** a repaid loan earns 65% of its scheduled interest (`INTEREST_REALISATION`, because most
  borrowers prepay). A defaulted loan loses 60% of principal (`LGD`). Both assumptions are in `engine/config.py`.
- **Recession:** income −15% (DTI recomputed), card utilisation +10 pts, LGD 70%, and a macro overlay that
  multiplies default odds by 1.4. **+2% rate:** int_rate +2, instalment and DTI recomputed, PD re-scored, and
  good loans earn the higher interest.
- **Reason codes:** TreeSHAP values (log-odds) per one-hot column are summed back to the original field.
  Rejections list the top 3 risk-raising factors; approvals list the top 3 risk-lowering factors. A test checks
  that contributions add up exactly to the model's log-odds.
- **Grounded assistant:** Gemini can only call 8 engine tools (scenario, compare, cutoff, cutoff-for-approval-rate,
  explain loan, drift, model summary, list scenarios), with `temperature=0`. After it answers, every number in
  the text is matched against the tool results (with rounding and %, K, M handling). If any number doesn't match,
  the answer is withheld and the deterministic tool result is shown instead. Tests cover both paths with a fake
  Gemini client.
- **PSI:** baseline = training sample. The holdout is stable (score PSI 0.000). The simulated recession pool
  triggers an alert (score PSI 0.354). The +2% pool flags int_rate (0.411).

### Limitations (worth saying in an interview)

- The dataset has no issue dates, so the split is random, not out-of-time, and drift is shown on simulated batches.
- Interest rate dominates because Lending Club priced loans by its own grade. The model partly learns LC's risk view.
- Profit uses assumed LGD and prepayment realisation rather than actual cash flows (not in this file).
- Scenario shocks are illustrative assumptions, not calibrated macro models.

## Data

Lending Club issued loans 2007–2015 with final status (`bad_loan` = charged off / default), as published in
H2O.ai's open `app-consumer-loan` repository.
