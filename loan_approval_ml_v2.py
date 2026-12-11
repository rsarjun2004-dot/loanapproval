"""
Loan Approval Prediction System v2 (pure machine learning)

Upgrades over v1
  * more models: LR, RF, GradientBoosting, HistGB, Stacking Ensemble
    (+ LightGBM / XGBoost automatically if they are installed)
  * probability calibration, so "84%" really means about 84%
  * decision threshold chosen by business cost, not a fixed 0.5
  * per-applicant explanations (why approved / rejected)
  * global feature importance + a simple fairness report
  * saves everything the web UI (app.py) needs

Usage
    python loan_approval_ml_v2.py                          # demo data
    python loan_approval_ml_v2.py --data loans.csv         # your data
    python loan_approval_ml_v2.py --cost-fp 8 --cost-fn 1  # costlier bad approvals
CSV: feature columns + a 0/1 target column (default name: loan_status, 1 = approved)
"""
import argparse
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingClassifier,
                              HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
MODEL_PATH = "loan_model.joblib"
REPORT_PATH = "model_report.json"


# ============================================================== data
def make_synthetic_data(n=6000, seed=SEED, target="loan_status"):
    """Demo data only. Use --data for a real dataset."""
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
    dti = (df.existing_debt + df.loan_amount) / df.annual_income
    z = (0.012 * (df.credit_score - 650) - 2.2 * dti
         + 0.04 * df.employment_years - 1.1 * df.past_defaults
         + 0.25 * (df.home_ownership != "Rent")
         + 0.15 * df.education.isin(["Master", "PhD"])
         + rng.normal(0, 0.8, n) + 0.8)
    df[target] = (1 / (1 + np.exp(-z)) > rng.uniform(0, 1, n)).astype(int)
    for c in ["annual_income", "employment_years", "education"]:
        df.loc[rng.choice(n, int(n * 0.03), replace=False), c] = np.nan
    return df


def add_features(X):
    """Generic ratio features (only added when the needed columns exist)."""
    X = X.copy()
    cols = set(X.columns)
    if {"loan_amount", "annual_income"} <= cols:
        X["loan_to_income"] = X.loan_amount / (X.annual_income + 1)
    if {"existing_debt", "annual_income"} <= cols:
        X["debt_to_income"] = X.existing_debt / (X.annual_income + 1)
    if {"loan_amount", "loan_term_months"} <= cols:
        X["monthly_payment_est"] = X.loan_amount / X.loan_term_months
    return X


def build_schema(X):
    """Describes the raw input columns (the UI builds its form from this)."""
    schema = []
    for c in X.columns:
        col = X[c].dropna()
        if pd.api.types.is_numeric_dtype(X[c]):
            schema.append({"name": c, "type": "number",
                           "min": float(col.min()), "max": float(col.max()),
                           "median": float(col.median()),
                           "integer": bool((col % 1 == 0).all())})
        else:
            schema.append({"name": c, "type": "category",
                           "choices": sorted(map(str, col.unique())),
                           "mode": str(col.mode().iloc[0])})
    return schema


# ============================================================ models
def base_models():
    m = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=3, class_weight="balanced",
            n_jobs=-1, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=SEED),
    }
    try:  # optional extras
        from lightgbm import LGBMClassifier
        m["LightGBM"] = LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                       class_weight="balanced", verbose=-1,
                                       random_state=SEED)
    except ImportError:
        pass
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = XGBClassifier(n_estimators=300, learning_rate=0.05,
                                     max_depth=4, eval_metric="logloss",
                                     random_state=SEED, n_jobs=-1)
    except ImportError:
        pass
    return m


def build_preprocessor(X):
    num = X.select_dtypes(include="number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ], sparse_threshold=0)


def candidates(pre):
    models = base_models()
    cands = {n: Pipeline([("pre", clone(pre)), ("model", m)])
             for n, m in models.items()}
    stack = StackingClassifier(
        estimators=[(n.replace(" ", "_"), clone(m)) for n, m in models.items()],
        final_estimator=LogisticRegression(max_iter=2000),
        cv=5, stack_method="predict_proba")
    cands["Stacking Ensemble"] = Pipeline([("pre", clone(pre)), ("model", stack)])
    return cands


GRIDS = {
    "Logistic Regression": {"model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
    "Random Forest": {"model__max_depth": [None, 6, 10, 16],
                      "model__min_samples_leaf": [1, 3, 5, 10, 20]},
    "Gradient Boosting": {"model__n_estimators": [100, 200, 300],
                          "model__learning_rate": [0.02, 0.05, 0.1],
                          "model__max_depth": [2, 3, 4]},
    "Hist Gradient Boosting": {"model__learning_rate": [0.02, 0.05, 0.1],
                               "model__max_depth": [None, 3, 5],
                               "model__max_leaf_nodes": [15, 31, 63],
                               "model__l2_regularization": [0, 0.1, 1.0]},
}


# ======================================================== utilities
def proba(model, X_raw):
    return model.predict_proba(add_features(X_raw))[:, 1]


def pick_threshold(y, p, cost_fp, cost_fn):
    """Cutoff with the lowest total business cost.
    FP = approved but should have been rejected (cost_fp)
    FN = rejected but should have been approved (cost_fn)"""
    y = np.asarray(y)
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    costs = []
    for t in grid:
        pred = p >= t
        costs.append(cost_fp * np.sum(pred & (y == 0))
                     + cost_fn * np.sum(~pred & (y == 1)))
    return float(grid[int(np.argmin(costs))])


def expected_cost(y, p, thr, cost_fp, cost_fn):
    y = np.asarray(y)
    pred = p >= thr
    c = cost_fp * np.sum(pred & (y == 0)) + cost_fn * np.sum(~pred & (y == 1))
    return float(c / len(y))


def permutation_importance_raw(model, X_raw, y, repeats=5):
    rng = np.random.default_rng(SEED)
    base = roc_auc_score(y, proba(model, X_raw))
    out = {}
    for c in X_raw.columns:
        drops = []
        for _ in range(repeats):
            Xp = X_raw.copy()
            Xp[c] = rng.permutation(Xp[c].values)
            drops.append(base - roc_auc_score(y, proba(model, Xp)))
        out[c] = float(np.mean(drops))
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def fairness_report(X_raw, y, p, thr):
    y = np.asarray(y)
    groups = {}
    if "age" in X_raw.columns:
        groups["age"] = pd.cut(X_raw["age"], [0, 30, 45, 60, 200],
                               labels=["<30", "30-44", "45-59", "60+"])
    for c in X_raw.select_dtypes(exclude="number").columns:
        if X_raw[c].nunique() <= 6:
            groups[c] = X_raw[c]
    rows = []
    for g, s in groups.items():
        for lvl in s.dropna().unique():
            m = (s == lvl).values
            if m.sum() < 30:
                continue
            rows.append({"attribute": g, "group": str(lvl), "n": int(m.sum()),
                         "actual_approval": float(y[m].mean()),
                         "model_approval": float((p[m] >= thr).mean())})
    return rows


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


# ============================================================= train
def train(df, target="loan_status", cost_fp=5.0, cost_fn=1.0):
    df = df.dropna(subset=[target])
    y = df[target].astype(int).reset_index(drop=True)
    X = df.drop(columns=[target]).reset_index(drop=True)
    print(f"Rows: {len(X)} | Approval rate: {y.mean():.1%}")
    print(f"Cost setup: bad approval = {cost_fp}, missed good loan = {cost_fn}\n")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    Xf_tr = add_features(X_tr)
    pre = build_preprocessor(Xf_tr)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # 1) compare algorithms
    print("5-fold CV ROC-AUC (training set):")
    cands = candidates(pre)
    cv_scores = {}
    for name, pipe in cands.items():
        s = cross_val_score(pipe, Xf_tr, y_tr, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_scores[name] = float(s.mean())
        print(f"  {name:<24} {s.mean():.4f} (+/- {s.std():.4f})")
    best_name = max(cv_scores, key=cv_scores.get)
    best = cands[best_name]
    print(f"\nBest: {best_name}")

    # 2) tune
    if best_name in GRIDS:
        print("Tuning hyperparameters...")
        n_iter = min(20, int(np.prod([len(v) for v in GRIDS[best_name].values()])))
        search = RandomizedSearchCV(best, GRIDS[best_name], n_iter=n_iter, cv=cv,
                                    scoring="roc_auc", n_jobs=-1, random_state=SEED)
        search.fit(Xf_tr, y_tr)
        best = search.best_estimator_
        print(f"Best params: {search.best_params_}")

    # 3) calibrate + pick cost-optimal threshold on a validation slice
    Xf_fit, Xf_val, y_fit, y_val = train_test_split(
        Xf_tr, y_tr, test_size=0.25, stratify=y_tr, random_state=SEED)
    cal = CalibratedClassifierCV(clone(best), cv=5, method="sigmoid").fit(Xf_fit, y_fit)
    thr = pick_threshold(y_val, cal.predict_proba(Xf_val)[:, 1], cost_fp, cost_fn)
    print(f"Cost-optimal threshold: {thr:.2f} (instead of 0.50)")

    model = CalibratedClassifierCV(clone(best), cv=5, method="sigmoid").fit(Xf_tr, y_tr)

    # 4) evaluate on untouched test set
    p_te = proba(model, X_te)
    pred = (p_te >= thr).astype(int)
    metrics = {
        "roc_auc": roc_auc_score(y_te, p_te),
        "pr_auc": average_precision_score(y_te, p_te),
        "accuracy": accuracy_score(y_te, pred),
        "precision": precision_score(y_te, pred),
        "recall": recall_score(y_te, pred),
        "f1": f1_score(y_te, pred),
        "brier": brier_score_loss(y_te, p_te),
        "cost_at_threshold": expected_cost(y_te, p_te, thr, cost_fp, cost_fn),
        "cost_at_0.5": expected_cost(y_te, p_te, 0.5, cost_fp, cost_fn),
    }
    metrics = {k: float(v) for k, v in metrics.items()}
    print("\n=== Test set ===")
    for k, v in metrics.items():
        print(f"  {k:<18} {v:.4f}")

    importance = permutation_importance_raw(model, X_te, y_te)
    fairness = fairness_report(X_te, y_te, p_te, thr)
    print("\nTop drivers (AUC drop when shuffled):")
    for k, v in list(importance.items())[:5]:
        print(f"  {k:<20} {v:.4f}")

    # 5) save bundle for predictions + UI
    order = np.argsort(p_te)
    ex = lambda i: {k: _clean(v) for k, v in X_te.iloc[i].items()}
    report = {"model_name": best_name, "cv_scores": cv_scores, "metrics": metrics,
              "threshold": thr, "cost_fp": cost_fp, "cost_fn": cost_fn,
              "importance": importance, "fairness": fairness,
              "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
              "approval_rate": float(y.mean())}
    reference = {}
    for c in X.columns:
        reference[c] = (float(X[c].median()) if pd.api.types.is_numeric_dtype(X[c])
                        else str(X[c].mode().iloc[0]))
    bundle = {"model": model, "threshold": thr, "schema": build_schema(X),
              "reference": reference, "report": report,
              "examples": {"likely_approve": ex(order[-1]),
                           "likely_reject": ex(order[0])}}
    joblib.dump(bundle, MODEL_PATH)
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {MODEL_PATH}, {REPORT_PATH}")
    return bundle


# =========================================================== predict
def load_bundle(path=MODEL_PATH):
    return joblib.load(path)


def _coerce(bundle, data):
    row = {}
    for f in bundle["schema"]:
        v = data.get(f["name"])
        if v is None or v == "" or (isinstance(v, float) and np.isnan(v)):
            row[f["name"]] = np.nan
        elif f["type"] == "number":
            row[f["name"]] = float(v)
        else:
            row[f["name"]] = str(v)
    return pd.DataFrame([row])[[f["name"] for f in bundle["schema"]]]


def explain(bundle, row_df, top=6):
    """Model-agnostic local explanation: replace each feature by a typical
    value and measure how the approval probability changes."""
    model, ref = bundle["model"], bundle["reference"]
    base = float(proba(model, row_df)[0])
    alts = []
    for c in row_df.columns:
        a = row_df.copy()
        a[c] = ref[c]
        alts.append(a)
    p_alt = proba(model, pd.concat(alts, ignore_index=True))
    out = []
    for c, pa in zip(row_df.columns, p_alt):
        val = row_df[c].iloc[0]
        out.append({"feature": c, "value": _clean(val) if not isinstance(val, str) else val,
                    "impact": float(base - pa)})
    out.sort(key=lambda d: -abs(d["impact"]))
    return out[:top]


def predict_one(bundle, data, with_explanation=True):
    row = _coerce(bundle, data)
    p = float(proba(bundle["model"], row)[0])
    res = {"probability": p, "threshold": bundle["threshold"],
           "decision": "APPROVE" if p >= bundle["threshold"] else "REJECT"}
    if with_explanation:
        res["factors"] = explain(bundle, row)
    return res


def predict(applicants, bundle=None):
    bundle = bundle or load_bundle()
    cols = [f["name"] for f in bundle["schema"]]
    X = applicants.reindex(columns=cols)
    p = proba(bundle["model"], X)
    out = applicants.copy()
    out["approval_probability"] = p.round(3)
    out["decision"] = np.where(p >= bundle["threshold"], "APPROVE", "REJECT")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="CSV file")
    ap.add_argument("--target", default="loan_status")
    ap.add_argument("--cost-fp", type=float, default=5.0,
                    help="cost of approving a loan that should be rejected")
    ap.add_argument("--cost-fn", type=float, default=1.0,
                    help="cost of rejecting a loan that should be approved")
    a = ap.parse_args()

    data = pd.read_csv(a.data) if a.data else make_synthetic_data(target=a.target)
    b = train(data, a.target, a.cost_fp, a.cost_fn)

    print("\n=== Example decisions ===")
    for label, row in b["examples"].items():
        r = predict_one(b, row)
        print(f"{label}: {r['decision']} ({r['probability']:.1%}) | top factors: "
              + ", ".join(f"{f['feature']} ({f['impact']:+.0%})" for f in r["factors"][:3]))
    print("\nNext: python app.py   then open http://127.0.0.1:5000")
