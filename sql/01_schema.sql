-- Raw landing table for the Lending Club loan file (one row per issued loan).
DROP TABLE IF EXISTS raw_loans;
CREATE TABLE raw_loans (
    loan_id               INTEGER PRIMARY KEY,
    loan_amnt             REAL,
    term                  TEXT,
    int_rate              REAL,
    emp_length            REAL,
    home_ownership        TEXT,
    annual_inc            REAL,
    purpose               TEXT,
    addr_state            TEXT,
    dti                   REAL,
    delinq_2yrs           REAL,
    revol_util            REAL,
    total_acc             REAL,
    bad_loan              INTEGER,
    longest_credit_length REAL,
    verification_status   TEXT
);
