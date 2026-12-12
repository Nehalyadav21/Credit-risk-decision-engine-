"""Load the raw CSV into SQLite, run the SQL quality checks, pull the modelling extract."""
import sqlite3

import pandas as pd

from .config import ARTIFACTS, DB_PATH, RAW_CSV, SQL_DIR


def _statements(path):
    sql = path.read_text()
    lines = [l for l in sql.splitlines() if not l.strip().startswith("--")]
    return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]


def build_database(csv_path=RAW_CSV, db_path=DB_PATH) -> None:
    raw = pd.read_csv(csv_path)
    raw.insert(0, "loan_id", range(1, len(raw) + 1))
    with sqlite3.connect(db_path) as con:
        con.executescript((SQL_DIR / "01_schema.sql").read_text())
        raw.to_sql("raw_loans", con, if_exists="append", index=False)
        con.executescript((SQL_DIR / "03_model_extract.sql").read_text())


def quality_report(db_path=DB_PATH) -> pd.DataFrame:
    rows = []
    with sqlite3.connect(db_path) as con:
        for stmt in _statements(SQL_DIR / "02_quality_checks.sql"):
            name, failing, total = con.execute(stmt).fetchone()
            rows.append({"check": name, "failing_rows": int(failing or 0), "total_rows": int(total),
                         "failing_pct": round(100 * (failing or 0) / total, 3)})
    report = pd.DataFrame(rows)
    ARTIFACTS.mkdir(exist_ok=True)
    report.to_csv(ARTIFACTS / "quality_report.csv", index=False)
    return report


def load_model_extract(db_path=DB_PATH) -> pd.DataFrame:
    with sqlite3.connect(db_path) as con:
        return pd.read_sql("SELECT * FROM model_loans", con)
