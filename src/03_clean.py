"""
Step 3: Data Cleaning & Feature Engineering (SQL ETL).
Handles special delinquency codes (96/98), casts string 'NA' values to numeric types,
creates missingness/anomaly indicator flags, and filters out invalid age records (< 18).
"""

import duckdb

DB_PATH = "../data/credit_risk.db"
with duckdb.connect(DB_PATH) as con:
    con.execute("""
    CREATE OR REPLACE TABLE clean_credit_data AS SELECT
    SeriousDlqin2yrs,
    RevolvingUtilizationOfUnsecuredLines,
    age,
    DebtRatio,
    NumberOfOpenCreditLinesAndLoans,
    NumberRealEstateLoansOrLines,
    CASE 
        WHEN "NumberOfTime30-59DaysPastDueNotWorse" IN (96, 98) THEN NULL
        ELSE "NumberOfTime30-59DaysPastDueNotWorse"
    END AS "NumberOfTime30-59DaysPastDueNotWorse",
    CASE 
        WHEN "NumberOfTime60-89DaysPastDueNotWorse" IN (96, 98) THEN NULL
        ELSE "NumberOfTime60-89DaysPastDueNotWorse"
    END AS "NumberOfTime60-89DaysPastDueNotWorse",
    CASE 
        WHEN "NumberOfTimes90DaysLate" IN (96, 98) THEN NULL
        ELSE "NumberOfTimes90DaysLate"
    END AS "NumberOfTimes90DaysLate",
    CASE 
        WHEN "NumberOfTime30-59DaysPastDueNotWorse" IN (96, 98) 
        OR "NumberOfTime60-89DaysPastDueNotWorse" IN (96, 98) 
        OR "NumberOfTimes90DaysLate" IN (96, 98) THEN 1
        ELSE 0
    END AS is_special_delq_code,
    CAST(NULLIF(MonthlyIncome, 'NA') AS DOUBLE) AS MonthlyIncome,
    CAST(NULLIF(NumberOfDependents, 'NA') AS INTEGER) AS NumberOfDependents,
    CASE WHEN NULLIF(TRIM(raw_credit_data.MonthlyIncome), 'NA') IS NULL THEN 1 ELSE 0 END AS is_income_missing
    FROM raw_credit_data
    WHERE age >= 18
    """)

    summary = con.execute("SUMMARIZE SELECT * FROM clean_credit_data").df()
    print(summary[["column_name", "column_type", "min", "max", "null_percentage"]].to_string(index=False))
