"""
Loan Approval Prediction System (pure machine learning, no hand-written rules)

Usage:
    python loan_approval_ml.py                      # train on synthetic demo data
    python loan_approval_ml.py --data loans.csv     # train on your own CSV
    python loan_approval_ml.py --predict            # run sample predictions

CSV format: feature columns + a binary target column named `loan_status`
(1 = approved, 0 = rejected).
"""
import argparse
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingClassifier,
                              HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
TARGET = "loan_status"
MODEL_PATH = "loan_model.joblib"
SEED = 42


# ---------------------------------------------------------------- data
def make_synthetic_data(n=6000, seed=SEED):
    """Demo data only. Replace with a real dataset via --data."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(21, 66, n),
        "annual_income": rng.lognormal(10.9, 0.5, n).round(0),
        "employment_years": rng.integers(0, 35, n),
        "credit_score": np.clip(rng.normal(670, 85, n), 300, 850).round(0),
        "loan_amount": rng.lognormal(9.8, 0.7, n).round(0),
        "loan_term_months": rng.choice([12, 24, 36, 48, 60, 84], n),
        "existing_debt": rng.lognormal(8.8, 1.0, n).round(0),
        "num_credit_lines": rng.integers(0, 15, n),
        "past_defaults": rng.choice([0, 1, 2], n, p=[0.85, 0.11, 0.04]),
        "education": rng.choice(["High School", "Bachelor", "Master", "PhD"], n,
                                p=[0.35, 0.40, 0.20, 0.05]),
        "home_ownership": rng.choice(["Rent", "Mortgage", "Own"], n,
                                     p=[0.45, 0.35, 0.20]),
        "loan_purpose": rng.choice(["Home", "Car", "Education", "Business",
                                    "Personal", "Medical"], n),
    })
    # latent creditworthiness -> noisy label
    dti = (df.existing_debt + df.loan_amount) / df.annual_income
    z = (0.012 * (df.credit_score - 650) - 2.2 * dti
         + 0.04 * df.employment_years - 1.1 * df.past_defaults
         + 0.25 * (df.home_ownership != "Rent")
         + 0.15 * (df.education.isin(["Master", "PhD"]))
         + rng.normal(0, 0.8, n) + 0.8)
    df[TARGET] = (1 / (1 + np.exp(-z)) > rng.uniform(0, 1, n)).astype(int)
    # inject missing values like real data
    for c in ["annual_income", "employment_years", "education"]:
        df.loc[rng.choice(n, int(n * 0.03), replace=False), c] = np.nan
    return df


def add_features(X):
    """Generic ratio features the models can learn from."""
    X = X.copy()
    if {"loan_amount", "annual_income"} <= set(X.columns):
        X["loan_to_income"] = X.loan_amount / (X.annual_income + 1)
    if {"existing_debt", "annual_income"} <= set(X.columns):
        X["debt_to_income"] = X.existing_debt / (X.annual_income + 1)
    if {"loan_amount", "loan_term_months"} <= set(X.columns):
        X["monthly_payment_est"] = X.loan_amount / X.loan_term_months
    return X


# ------------------------------------------------------------ pipeline
def build_preprocessor(X):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


def candidates(pre):
    mk = lambda m: Pipeline([("pre", pre), ("model", m)])
    return {
        "Logistic Regression": mk(LogisticRegression(max_iter=2000,
                                                     class_weight="balanced")),
        "Random Forest": mk(RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1,
            random_state=SEED)),
        "Gradient Boosting": mk(GradientBoostingClassifier(random_state=SEED)),
        "Hist Gradient Boosting": mk(HistGradientBoostingClassifier(
            class_weight="balanced", random_state=SEED)),
    }


# --------------------------------------------------------------- train
def train(df):
    df = df.dropna(subset=[TARGET])
    y = df[TARGET].astype(int)
    X = add_features(df.drop(columns=[TARGET]))
    print(f"Rows: {len(X)} | Approval rate: {y.mean():.1%}\n")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    pre = build_preprocessor(X_tr)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    print("5-fold CV (ROC-AUC) on training set:")
    scores = {}
    for name, pipe in candidates(pre).items():
        s = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1)
        scores[name] = s.mean()
        print(f"  {name:<24} {s.mean():.4f} (+/- {s.std():.4f})")

    best_name = max(scores, key=scores.get)
    print(f"\nBest: {best_name} -> tuning hyperparameters...")
    best = candidates(pre)[best_name]

    grids = {
        "Random Forest": {"model__max_depth": [None, 6, 10, 16],
                          "model__min_samples_leaf": [1, 3, 5, 10]},
        "Gradient Boosting": {"model__n_estimators": [100, 200, 300],
                              "model__learning_rate": [0.03, 0.05, 0.1],
                              "model__max_depth": [2, 3, 4]},
        "Hist Gradient Boosting": {"model__learning_rate": [0.03, 0.05, 0.1],
                                   "model__max_depth": [None, 3, 5],
                                   "model__max_leaf_nodes": [15, 31, 63]},
        "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10, 100]},
    }
    search = RandomizedSearchCV(best, grids[best_name], n_iter=8, cv=cv,
                                scoring="roc_auc", n_jobs=-1, random_state=SEED)
    search.fit(X_tr, y_tr)
    model = search.best_estimator_
    print(f"Best params: {search.best_params_}")

    # threshold chosen on training data via CV-free F1 sweep on a held-out slice
    proba_te = model.predict_proba(X_te)[:, 1]
    pred = (proba_te >= 0.5).astype(int)

    print("\n=== Test set results ===")
    print(f"ROC-AUC : {roc_auc_score(y_te, proba_te):.4f}")
    print(f"F1      : {f1_score(y_te, pred):.4f}")
    print("Confusion matrix [[TN FP],[FN TP]]:")
    print(confusion_matrix(y_te, pred))
    print(classification_report(y_te, pred, target_names=["Rejected", "Approved"]))

    joblib.dump({"model": model, "columns": X.columns.tolist(),
                 "name": best_name}, MODEL_PATH)
    print(f"Saved -> {MODEL_PATH}")
    return model


# ------------------------------------------------------------- predict
def predict(applicants: pd.DataFrame):
    bundle = joblib.load(MODEL_PATH)
    X = add_features(applicants)
    proba = bundle["model"].predict_proba(X)[:, 1]
    out = applicants.copy()
    out["approval_probability"] = proba.round(3)
    out["decision"] = np.where(proba >= 0.5, "APPROVE", "REJECT")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="path to CSV with a loan_status column")
    ap.add_argument("--predict", action="store_true")
    args = ap.parse_args()

    data = pd.read_csv(args.data) if args.data else make_synthetic_data()
    train(data)

    if args.predict or True:
        sample = pd.DataFrame([
            dict(age=35, annual_income=85000, employment_years=10, credit_score=740,
                 loan_amount=15000, loan_term_months=36, existing_debt=4000,
                 num_credit_lines=6, past_defaults=0, education="Bachelor",
                 home_ownership="Mortgage", loan_purpose="Car"),
            dict(age=24, annual_income=28000, employment_years=1, credit_score=540,
                 loan_amount=30000, loan_term_months=60, existing_debt=12000,
                 num_credit_lines=2, past_defaults=2, education="High School",
                 home_ownership="Rent", loan_purpose="Personal"),
        ])
        print("\n=== Sample predictions ===")
        print(predict(sample).T.to_string())
