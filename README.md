# Credit Risk PD Scorecard (DuckDB + Python)

End-to-end Probability of Default (PD) credit scoring pipeline built in SQL (DuckDB) and Python (`optbinning`, `scikit-learn`) following standard banking regulatory practices (Weight of Evidence, Information Value, Logistic Regression, and PDO-scaled Scorecard).

## Key Results (Out-of-Sample Test Set — 30%)
- **Test ROC AUC:** `0.8500` (Train: `0.8509` — no overfitting)
- **Test Gini Coefficient:** `0.7000` (Train: `0.7019`)
- **IFRS 9 Calibration Alignment:** Mean Predicted PD `6.58%` vs. Actual Default Rate `6.68%`
- **Scorecard Calibration:** `Base Score = 600`, `Base Odds = 50:1`, `PDO = 20` (Score range: `430.7 – 634.3` pts, Mean: `583.6` pts)

## Project Architecture
1. `src/01_ingest.py` — Loads raw credit portfolio data (`150,000` records) into a local DuckDB analytical database (`raw_credit_data`).
2. `src/02_eda.py` — SQL-based Exploratory Data Analysis uncovering data anomalies (`age = 0`, special delinquency codes `96`/`98`, string `"NA"` values in income/dependents).
3. `src/03_clean.py` — SQL ETL pipeline creating `clean_credit_data` (`149,999` valid records, `age >= 18`, special codes mapped to `NULL` with binary indicator flags, proper numeric type casting).
4. `src/04_model.py` — Stratified `70/30` train/test split, optimal monotonic binning with WoE transformation, Information Value feature selection (`IV >= 0.02`, 10 features selected), Logistic Regression training, and model serialization (`models/scorecard.joblib`).
5. `src/05_scorecard.py` — Loads the serialized scorecard artifact, exports the additive PDO points table (`reports/scorecard_table.csv`), validates IFRS 9 probability calibration, and simulates business approval/bad rates across candidate score cut-offs (`reports/cutoff_analysis.csv`).

## Top Predictive Features (Information Value)
| Feature | IV | Selected |
| :--- | :---: | :---: |
| `RevolvingUtilizationOfUnsecuredLines` | 1.1138 | Yes |
| `NumberOfTimes90DaysLate` | 0.8515 | Yes |
| `NumberOfTime30-59DaysPastDueNotWorse` | 0.7275 | Yes |
| `age` | 0.2476 | Yes |
| `MonthlyIncome` | 0.0853 | Yes |

## Business Cut-Off Simulation (Test Set)
| Cut-Off Score | Approval Rate | Accepted Clients | Accepted Bad Rate | Bad Capture Rate |
| :---: | :---: | :---: | :---: | :---: |
| **520** | 93.92% | 42,264 | 4.35% | 38.90% |
| **540** | 89.31% | 40,191 | 3.46% | 53.82% |
| **560** | **77.79%** | **35,005** | **2.35%** | **72.67%** |
| **580** | 62.80% | 28,260 | 1.57% | 85.24% |
| **600** | 40.70% | 18,317 | 0.90% | 94.55% |
| **620** | 7.84% | 3,529 | 0.68% | 99.20% |

- **Business Takeaway:** Setting the decision threshold at **560 points** retains **77.79%** of applicants while cutting portfolio default risk nearly threefold (from `6.68%` down to `2.35%`) and capturing **72.67%** of all defaults.

## Model Validation & Risk Separation
![ROC Curve](reports/roc_curve.png)
![Score Distribution](reports/score_distribution.png)
![Calibration Curve](reports/calibration_curve.png)

## How to Run
```bash
pip install -r requirements.txt
cd src
python 01_ingest.py
python 02_eda.py
python 03_clean.py
python 04_model.py
python 05_scorecard.py