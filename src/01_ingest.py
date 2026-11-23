"""
Step 1: Data Ingestion.
Loads raw credit portfolio data from CSV into a local DuckDB analytical database.
"""

import duckdb

with duckdb.connect("../data/credit_risk.db") as con:

    con.execute("CREATE OR REPLACE TABLE raw_credit_data AS SELECT column00 AS client_id, * EXCLUDE (column00) FROM read_csv_auto('../data/cs-training.csv')")

    row_count = con.execute("SELECT COUNT(*) FROM raw_credit_data").fetchone()[0]
print(row_count)








