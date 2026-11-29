"""
Step 5: Scorecard Validation, Calibration & Business Cut-Off Analysis.
Loads the serialized scorecard artifact, exports the PDO points table,
generates ROC, Score Distribution, and Calibration plots, and simulates
business approval/bad rates across candidate score cut-offs.
"""

import os
import duckdb
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.calibration import calibration_curve

DB_PATH = "../data/credit_risk.db"
MODEL_PATH = "../models/scorecard.joblib"
REPORTS_DIR = "../reports"

os.makedirs(REPORTS_DIR, exist_ok=True)

with duckdb.connect(DB_PATH) as con:
    df = con.execute("SELECT * FROM clean_credit_data").df()

y = df["SeriousDlqin2yrs"]
X = df.drop(columns=["SeriousDlqin2yrs"])

# Reconstruct exact out-of-sample test split (no retraining!)
_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

scorecard = joblib.load(MODEL_PATH)

# 1. Scorecard points table
sc_table = scorecard.table(style="summary")
print("=== SCORECARD POINTS TABLE ===")
print(sc_table.to_string(index=False))
sc_table.to_csv(os.path.join(REPORTS_DIR, "scorecard_table.csv"), index=False)

# 2. Out-of-sample scoring & validation metrics
test_scores = scorecard.score(X_test)
pred_test = scorecard.predict_proba(X_test)[:, 1]
auc_test = roc_auc_score(y_test, pred_test)
gini_test = 2 * auc_test - 1

print(f"\nMean score (Test): {test_scores.mean():.1f} pts | Min: {test_scores.min():.1f} | Max: {test_scores.max():.1f}")
print(f"Test ROC AUC: {auc_test:.4f} | Test Gini: {gini_test:.4f}")
print(f"Mean Predicted PD: {pred_test.mean()*100:.2f}% | Actual Default Rate: {y_test.mean()*100:.2f}%")

# 3. Plot 1: ROC curve (test set)
fpr, tpr, _ = roc_curve(y_test, pred_test)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color="#1f77b4", lw=2, label=f"Scorecard ROC (AUC = {auc_test:.4f}, Gini = {gini_test:.4f})")
plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random model (AUC = 0.50)")
plt.xlabel("False Positive Rate (1 - Specificity)")
plt.ylabel("True Positive Rate (Sensitivity)")
plt.title("ROC Curve — PD Credit Scorecard (Test Set)")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, "roc_curve.png"), dpi=150)
plt.close()

# 4. Plot 2: Score distribution (Good vs Bad clients)
plt.figure(figsize=(9, 6))
plt.hist(test_scores[y_test == 0], bins=40, alpha=0.65, density=True, color="#2ca02c", label="Good clients (No Default)")
plt.hist(test_scores[y_test == 1], bins=40, alpha=0.65, density=True, color="#d62728", label="Bad clients (Default)")
plt.xlabel("Credit Score (Points)")
plt.ylabel("Density")
plt.title("Score Distribution — Risk Separation (Test Set)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, "score_distribution.png"), dpi=150)
plt.close()

# 5. Plot 3: Calibration Curve (Predicted PD vs Actual Default Rate)
prob_true, prob_pred = calibration_curve(y_test, pred_test, n_bins=10, strategy="quantile")
plt.figure(figsize=(8, 6))
plt.plot(prob_pred, prob_true, marker="o", lw=2, color="#ff7f0e", label="PD Scorecard (Deciles)")
plt.plot([0, prob_pred.max()], [0, prob_pred.max()], linestyle="--", color="gray", label="Perfect Calibration (y = x)")
plt.xlabel("Mean Predicted Probability of Default (PD)")
plt.ylabel("Observed Default Rate")
plt.title("Calibration Curve — IFRS 9 PD Alignment (Test Set)")
plt.legend(loc="upper left")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(REPORTS_DIR, "calibration_curve.png"), dpi=150)
plt.close()

# 6. Business Cut-Off Simulation Table
cutoffs = [520, 540, 560, 580, 600, 620]
total_clients = len(y_test)
total_bads = y_test.sum()

cutoff_rows = []
for cut in cutoffs:
    approved_mask = test_scores >= cut
    approved_count = approved_mask.sum()
    approval_rate = (approved_count / total_clients) * 100
    accepted_bads = y_test[approved_mask].sum()
    accepted_bad_rate = (accepted_bads / approved_count) * 100 if approved_count > 0 else 0.0
    rejected_bads = total_bads - accepted_bads
    bad_capture_rate = (rejected_bads / total_bads) * 100

    cutoff_rows.append({
        "cutoff_score": cut,
        "approval_rate_pct": round(approval_rate, 2),
        "accepted_clients": int(approved_count),
        "accepted_bad_rate_pct": round(accepted_bad_rate, 2),
        "bad_capture_rate_pct": round(bad_capture_rate, 2)
    })

cutoff_df = pd.DataFrame(cutoff_rows)
print("\n=== BUSINESS CUT-OFF SIMULATION (TEST SET) ===")
print(cutoff_df.to_string(index=False))
cutoff_df.to_csv(os.path.join(REPORTS_DIR, "cutoff_analysis.csv"), index=False)

print("\nSaved scorecard_table.csv, cutoff_analysis.csv, and 3 validation plots to reports/!")
