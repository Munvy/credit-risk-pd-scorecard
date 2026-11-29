"""
Step 4: WoE Binning, Feature Selection, PD Model Training & Serialization.
Performs a stratified 70/30 train-test split, optimal monotonic binning with WoE
transformation, Information Value (IV) feature selection, Logistic Regression
training, PDO scorecard fitting, and model serialization via joblib.
"""

import os
import duckdb
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from optbinning import BinningProcess, Scorecard

DB_PATH = "../data/credit_risk.db"
MODEL_DIR = "../models"
MODEL_PATH = os.path.join(MODEL_DIR, "scorecard.joblib")

with duckdb.connect(DB_PATH) as con:
    df = con.execute("SELECT * FROM clean_credit_data").df()

y = df["SeriousDlqin2yrs"]
X = df.drop(columns=["SeriousDlqin2yrs"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

variable_names = list(X.columns)

binning_process = BinningProcess(
    variable_names=variable_names,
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

# 1. Information Value (IV) ranking from fitted binning process
summary_iv = scorecard.binning_process_.summary()
print("\n=== RANKING INFORMATION VALUE (IV) ===")
print(summary_iv[["name", "dtype", "status", "selected", "n_bins", "iv"]]
      .sort_values(by="iv", ascending=False)
      .to_string(index=False))

# 2. Discrimination & Calibration metrics (Train vs Test)
pred_train = scorecard.predict_proba(X_train)[:, 1]
pred_test = scorecard.predict_proba(X_test)[:, 1]

auc_train = roc_auc_score(y_train, pred_train)
auc_test = roc_auc_score(y_test, pred_test)

gini_train = 2 * auc_train - 1
gini_test = 2 * auc_test - 1

brier_train = brier_score_loss(y_train, pred_train)
brier_test = brier_score_loss(y_test, pred_test)

print("\n=== PD MODEL RESULTS (LOGISTIC REGRESSION ON WoE) ===")
print(f"Train ROC AUC: {auc_train:.4f} | Train Gini: {gini_train:.4f} | Brier: {brier_train:.4f}")
print(f"Test  ROC AUC: {auc_test:.4f} | Test  Gini: {gini_test:.4f} | Brier: {brier_test:.4f}")

# 3. Serialize fitted scorecard artifact for production/reporting
os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump(scorecard, MODEL_PATH)
print(f"\nSaved fitted scorecard artifact to {MODEL_PATH}")
