"""Training, evaluation and drift detection. All demo data is SYNTHETIC."""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET = "approved"

def synthetic_loans(n=3000, seed=42, drift=False):
    r = np.random.default_rng(seed)
    income = r.lognormal(10.8 - (0.3 if drift else 0), 0.4, n)
    score = np.clip(r.normal(680 - (40 if drift else 0), 70, n), 300, 850)
    loan = r.lognormal(9.8 + (0.25 if drift else 0), 0.5, n)
    age = r.integers(21, 65, n)
    job = r.choice(["salaried", "self_employed", "unemployed"], n,
                   p=[.5, .35, .15] if drift else [.7, .22, .08])
    z = (score - 660) / 50 - 2.5 * (loan / income - .45) - 1.5 * (job == "unemployed")
    y = (r.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return pd.DataFrame({"income": income.round(), "credit_score": score.round(),
                         "loan_amount": loan.round(), "age": age,
                         "employment": job, TARGET: y})

def evaluate(model, df, target=TARGET):
    X, y = df[list(model.feature_names_in_)], df[target]
    pred, prob = model.predict(X), model.predict_proba(X)[:, 1]
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, prob) if y.nunique() == 2 else None}

def train(df, target=TARGET):
    """Binary classification (labels 0/1). Returns (pipeline, holdout metrics)."""
    X, y = df.drop(columns=target), df[target]
    cats = [c for c in X if not pd.api.types.is_numeric_dtype(X[c])]
    model = Pipeline([
        ("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cats)],
                                   remainder="passthrough")),
        ("clf", RandomForestClassifier(n_estimators=100, min_samples_leaf=5, random_state=42))])
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=.25, stratify=y, random_state=42)
    model.fit(Xa, ya)
    return model, evaluate(model, Xb.assign(**{target: yb}), target)

def psi(ref, cur, numeric):
    if numeric:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
        inner = edges[1:-1]
        a = np.bincount(np.searchsorted(inner, ref), minlength=len(inner) + 1)
        b = np.bincount(np.searchsorted(inner, cur), minlength=len(inner) + 1)
    else:
        keys = sorted(set(ref) | set(cur))
        a = np.array([(ref == k).sum() for k in keys])
        b = np.array([(cur == k).sum() for k in keys])
    a, b = np.clip(a / a.sum(), 1e-4, None), np.clip(b / b.sum(), 1e-4, None)
    return float(((b - a) * np.log(b / a)).sum())

def detect_drift(ref, cur, features, alpha=0.05):
    """Data (input) drift only. It does NOT prove concept drift or lower accuracy."""
    out = []
    for f in features:
        a, b = ref[f].dropna(), cur[f].dropna()
        numeric = pd.api.types.is_numeric_dtype(a)
        if numeric:
            test, p = "ks", ks_2samp(a, b).pvalue
        else:
            table = pd.concat([a.value_counts(), b.value_counts()], axis=1).fillna(0)
            test, p = "chi_square", chi2_contingency(table.T).pvalue
        value = psi(a.to_numpy(), b.to_numpy(), numeric)
        # require significance AND a meaningful effect size
        out.append({"feature": f, "test": test, "p_value": float(p), "psi": value,
                    "drifted": bool(p < alpha and value >= 0.1)})
    return out

def evidently_report(ref, cur):
    from evidently import Report
    from evidently.presets import DataDriftPreset
    return Report([DataDriftPreset()]).run(current_data=cur, reference_data=ref).dict()
