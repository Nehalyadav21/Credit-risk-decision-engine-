-- Data-quality checks. Each query returns: check_name, failing_rows, total_rows.
-- engine/db.py runs every statement and writes artifacts/quality_report.csv.

SELECT 'missing_annual_inc' AS check_name, SUM(annual_inc IS NULL) AS failing_rows, COUNT(*) AS total_rows FROM raw_loans;
SELECT 'missing_emp_length', SUM(emp_length IS NULL), COUNT(*) FROM raw_loans;
SELECT 'missing_revol_util', SUM(revol_util IS NULL), COUNT(*) FROM raw_loans;
SELECT 'missing_credit_history', SUM(total_acc IS NULL OR longest_credit_length IS NULL OR delinq_2yrs IS NULL), COUNT(*) FROM raw_loans;
SELECT 'non_positive_income', SUM(annual_inc <= 0), COUNT(*) FROM raw_loans;
SELECT 'extreme_income_over_1m', SUM(annual_inc > 1000000), COUNT(*) FROM raw_loans;
SELECT 'dti_out_of_range', SUM(dti < 0 OR dti > 60), COUNT(*) FROM raw_loans;
SELECT 'revol_util_over_120', SUM(revol_util > 120), COUNT(*) FROM raw_loans;
SELECT 'int_rate_out_of_range', SUM(int_rate < 3 OR int_rate > 35), COUNT(*) FROM raw_loans;
SELECT 'loan_amnt_out_of_range', SUM(loan_amnt < 500 OR loan_amnt > 40000), COUNT(*) FROM raw_loans;
SELECT 'unknown_term', SUM(term NOT IN ('36 months', '60 months')), COUNT(*) FROM raw_loans;
SELECT 'rare_home_ownership', SUM(home_ownership NOT IN ('RENT', 'OWN', 'MORTGAGE')), COUNT(*) FROM raw_loans;
SELECT 'invalid_target', SUM(bad_loan NOT IN (0, 1) OR bad_loan IS NULL), COUNT(*) FROM raw_loans;
SELECT 'duplicate_rows', COUNT(*) - COUNT(DISTINCT loan_amnt || term || int_rate || IFNULL(emp_length,'') || home_ownership || IFNULL(annual_inc,'')
       || purpose || addr_state || dti || IFNULL(delinq_2yrs,'') || IFNULL(revol_util,'') || IFNULL(total_acc,'') || bad_loan
       || IFNULL(longest_credit_length,'') || verification_status), COUNT(*) FROM raw_loans;
