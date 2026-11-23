"""
Step 5: Scorecard Calibration & Validation Plots.
Converts WoE logistic regression log-odds into a PDO-scaled points table
and exports ROC curve and score distribution plots.
"""

import duckdb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from optbinning import BinningProcess, Scorecard

DB_PATH = "../data/credit_risk.db"

with duckdb.connect(DB_PATH) as con:
    df = con.execute("SELECT * FROM clean_credit_data").df()

y = df["SeriousDlqin2yrs"]
X = df.drop(columns=["SeriousDlqin2yrs"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

binning_process = BinningProcess(
    variable_names=list(X.columns),
    selection_criteria={"iv": {"min": 0.02}}
)

estimator = LogisticRegression(random_state=42)

scorecard = Scorecard(
    binning_process=binning_process,
    estimator=estimator,
    scaling_method="pdo_odds",
    scaling_method_params={"pdo": 20, "odds": 50, "scorecard_points": 600}
)
scorecard.fit(X_train, y_train)

# 1. Scorecard points table
sc_table = scorecard.table(style="summary")
print("=== SCORECARD POINTS TABLE ===")
print(sc_table.to_string(index=False))

# 2. Out-of-sample scoring & validation metrics
test_scores = scorecard.score(X_test)
pred_test = scorecard.predict_proba(X_test)[:, 1]
auc_test = roc_auc_score(y_test, pred_test)
gini_test = 2 * auc_test - 1

print(f"\nMean score (Test): {test_scores.mean():.1f} pts | Min: {test_scores.min():.1f} | Max: {test_scores.max():.1f}")
print(f"Test ROC AUC: {auc_test:.4f} | Test Gini: {gini_test:.4f}")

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
plt.savefig("../reports/roc_curve.png", dpi=150)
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
plt.savefig("../reports/score_distribution.png", dpi=150)
plt.close()

# 5. Export scorecard table to CSV
sc_table.to_csv("../reports/scorecard_table.csv", index=False)
print("\nSaved plots and scorecard_table.csv to reports/!")