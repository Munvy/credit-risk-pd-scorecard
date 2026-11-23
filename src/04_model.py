"""
Step 4: WoE Binning, Feature Selection & PD Model Training.
Performs a stratified 70/30 train-test split, optimal monotonic binning with WoE
transformation, Information Value (IV) feature selection, and Logistic Regression training.
"""

import duckdb
from sklearn.model_selection import train_test_split
from optbinning import BinningProcess
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

DB_PATH = "../data/credit_risk.db"

with duckdb.connect(DB_PATH) as con:
    df = con.execute("SELECT * FROM clean_credit_data").df()

y = df["SeriousDlqin2yrs"]
X = df.drop(columns=["SeriousDlqin2yrs"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

print(X_train.shape, X_test.shape)

variable_names = list(X.columns)

binning_process = BinningProcess(
    variable_names=variable_names,
    selection_criteria={"iv": {"min": 0.02}}
)
binning_process.fit(X_train, y_train)

summary_iv = binning_process.summary()
print("\n=== RANKING INFORMATION VALUE (IV) ===")
print(summary_iv[["name", "dtype", "status", "selected", "n_bins", "iv"]].sort_values(by="iv", ascending=False).to_string(index=False))

X_train_woe = binning_process.transform(X_train, metric="woe")
X_test_woe = binning_process.transform(X_test, metric="woe")

model = LogisticRegression(random_state=42)
model.fit(X_train_woe, y_train)

pred_train = model.predict_proba(X_train_woe)[:, 1]
pred_test = model.predict_proba(X_test_woe)[:, 1]

auc_train = roc_auc_score(y_train, pred_train)
auc_test = roc_auc_score(y_test, pred_test)

gini_train = 2 * auc_train - 1
gini_test = 2 * auc_test - 1

print("\n=== PD MODEL RESULTS (LOGISTIC REGRESSION ON WoE) ===")
print(f"Train ROC AUC: {auc_train:.4f} | Train Gini: {gini_train:.4f}")
print(f"Test  ROC AUC: {auc_test:.4f} | Test  Gini: {gini_test:.4f}")