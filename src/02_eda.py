"""
Step 2: Exploratory Data Analysis (EDA) & Data Quality Audit.
Inspects target distribution, summary statistics, missing value traps,
and special delinquency codes (96/98) in raw_credit_data.
"""

import duckdb

DB_PATH = "../data/credit_risk.db"

with duckdb.connect(DB_PATH) as con:
    # 1. Baseline target distribution (Default Rate)
    target_summary = con.execute("""
        SELECT
            COUNT(*) AS total_clients,
            SUM(SeriousDlqin2yrs) AS defaults,
            ROUND(AVG(SeriousDlqin2yrs) * 100, 2) AS default_rate_pct
        FROM raw_credit_data
    """).df()

    print("\n=== 1. TARGET DISTRIBUTION ===")
    print(target_summary.to_string(index=False))

    # 2. Descriptive statistics & data types audit
    eda_summary = con.execute("SUMMARIZE SELECT * FROM raw_credit_data").df()
    cols = ["column_name", "column_type", "min", "q25", "q50", "q75", "max", "null_percentage"]

    print("\n=== 2. SUMMARY STATISTICS ===")
    print(eda_summary[cols].to_string(index=False))

    # 3. Special codes investigation in 90+ days delinquency
    late_90_anomalies = con.execute("""
        SELECT
            NumberOfTimes90DaysLate,
            COUNT(*) AS client_count,
            ROUND(AVG(SeriousDlqin2yrs) * 100, 2) AS default_rate_pct
        FROM raw_credit_data
        WHERE NumberOfTimes90DaysLate > 15
        GROUP BY NumberOfTimes90DaysLate
        ORDER BY NumberOfTimes90DaysLate
    """).df()

    print("\n=== 3. 90+ DAYS LATE ANOMALIES ===")
    print(late_90_anomalies.to_string(index=False))



