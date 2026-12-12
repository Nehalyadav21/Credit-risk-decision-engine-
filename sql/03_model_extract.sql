-- Modelling extract: applies the exclusions the quality checks motivate and
-- standardises categories. Missing emp_length / revol_util stay NULL and are
-- imputed (with a missing flag) inside the model pipeline.
DROP VIEW IF EXISTS model_loans;
CREATE VIEW model_loans AS
SELECT
    loan_id,
    loan_amnt,
    CAST(SUBSTR(term, 1, 2) AS INTEGER)                        AS term_months,
    int_rate,
    emp_length,
    CASE WHEN home_ownership IN ('RENT','OWN','MORTGAGE') THEN home_ownership ELSE 'OTHER' END AS home_ownership,
    annual_inc,
    purpose,
    addr_state,
    dti,
    delinq_2yrs,
    MIN(revol_util, 120.0)                                      AS revol_util,   -- cap a handful of >120% values
    total_acc,
    longest_credit_length,
    verification_status,
    bad_loan
FROM raw_loans
WHERE annual_inc IS NOT NULL
  AND annual_inc > 0
  AND annual_inc <= 1000000          -- drop implausible incomes
  AND dti BETWEEN 0 AND 60
  AND total_acc IS NOT NULL          -- no bureau history recorded
  AND longest_credit_length IS NOT NULL
  AND delinq_2yrs IS NOT NULL
  AND bad_loan IN (0, 1);
