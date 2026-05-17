"""
Pre-Acute Sentinel — Model Training & Risk Scoring
==================================================
Trains a binary classifier on engineered SNF resident features and produces a
1-100 Risk Score for every resident in the cohort.

Two models are fit for comparison:
    1. Logistic Regression  — interpretable, easy to explain to clinicians
    2. Random Forest        — typically stronger AUC, gives feature importance

The Random Forest is kept as the production model; the Logistic Regression
coefficients are kept as a "white-box" explanation companion.

Outputs:
    data/risk_scores.csv     — resident_id, risk_score, tier (Red/Yellow/Green),
                               top_3_drivers (human-readable)
    data/model_metrics.json  — AUC, precision/recall at the Red threshold
    data/feature_importance.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data"
DATA.mkdir(exist_ok=True)

FEATURES = [
    "age",
    "length_of_stay_days",
    "temp_latest_f",
    "o2_sat_latest",
    "sbp_latest",
    "temp_sd_72h",
    "o2_sd_72h",
    "sbp_sd_72h",
    "hr_sd_72h",
    "nlp_trigger_count_24h",
    "adl_drop_7d",
    "abnormal_labs_count",
    "new_high_risk_med_72h",
    "distinct_caregivers_48h",
    "days_since_last_hosp",
]

# Human-readable labels for the dashboard / clinician handoff
LABELS = {
    "age": "Advanced age",
    "length_of_stay_days": "Length of stay",
    "temp_latest_f": "Recent temperature",
    "o2_sat_latest": "Recent O₂ saturation",
    "sbp_latest": "Recent systolic BP",
    "temp_sd_72h": "Temperature volatility (72h)",
    "o2_sd_72h": "O₂ saturation volatility (72h)",
    "sbp_sd_72h": "Blood-pressure volatility (72h)",
    "hr_sd_72h": "Heart-rate volatility (72h)",
    "nlp_trigger_count_24h": "Concerning notes keywords (24h)",
    "adl_drop_7d": "ADL decline (7-day)",
    "abnormal_labs_count": "Abnormal lab values",
    "new_high_risk_med_72h": "New high-risk medication",
    "distinct_caregivers_48h": "Staffing inconsistency",
    "days_since_last_hosp": "Days since last hospitalization",
}

TARGET = "hospitalized_72h"


def per_resident_top_drivers(X_row: pd.Series, importances: pd.Series, k: int = 3) -> list[str]:
    """Cheap explanation: high z-score × global importance.

    Not as principled as SHAP, but readable and fast enough for a 400-bed daily
    refresh. Returns up to k human-readable driver strings.
    """
    mean = _train_mean.reindex(X_row.index)
    std = _train_std.reindex(X_row.index).replace(0, 1)
    z = (X_row - mean) / std
    # For features where LOW is bad (O2, BP), flip sign so 'high contribution' = more dangerous
    inverse_features = {"o2_sat_latest", "sbp_latest"}
    contrib = z.copy()
    for f in inverse_features:
        if f in contrib.index:
            contrib[f] = -contrib[f]
    contrib = contrib * importances
    contrib = contrib.sort_values(ascending=False).head(k)
    # Only keep ones that are actually elevated vs. the mean (positive contribution)
    contrib = contrib[contrib > 0]
    return [LABELS.get(f, f) for f in contrib.index]


# module-level holders so the explain function above can see them
_train_mean: pd.Series | None = None
_train_std: pd.Series | None = None


def main() -> None:
    global _train_mean, _train_std

    df = pd.read_csv(DATA / "residents.csv")
    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    _train_mean = X_train.mean()
    _train_std = X_train.std().replace(0, 1)

    # ---- Random Forest (production) -------------------------------------
    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=6,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_proba = rf.predict_proba(X_test)[:, 1]

    # ---- Logistic Regression (for interpretability) ---------------------
    scaler = StandardScaler().fit(X_train)
    lr = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
    lr.fit(scaler.transform(X_train), y_train)
    lr_proba = lr.predict_proba(scaler.transform(X_test))[:, 1]

    metrics = {}
    for name, proba in [("random_forest", rf_proba), ("logistic_regression", lr_proba)]:
        auc = roc_auc_score(y_test, proba)
        pr_auc = average_precision_score(y_test, proba)
        # treat top decile as the "Red" alert tier — clinically defensible default
        threshold = np.quantile(proba, 0.85)
        pred = (proba >= threshold).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_test, pred, average="binary", zero_division=0
        )
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        metrics[name] = {
            "auc": round(float(auc), 3),
            "pr_auc": round(float(pr_auc), 3),
            "red_threshold": round(float(threshold), 3),
            "precision_at_red": round(float(prec), 3),
            "recall_at_red": round(float(rec), 3),
            "f1_at_red": round(float(f1), 3),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }

    # ---- Production scoring: score every resident in the cohort ---------
    proba_all = rf.predict_proba(X)[:, 1]
    risk_score = (proba_all * 100).round().astype(int)

    # Tiers — anchored on PROBABILITY (not score) so they're stable across refreshes
    p85 = np.quantile(proba_all, 0.85)
    p60 = np.quantile(proba_all, 0.60)
    tier = np.where(proba_all >= p85, "Red",
            np.where(proba_all >= p60, "Yellow", "Green"))

    # Per-resident top drivers
    importances = pd.Series(rf.feature_importances_, index=FEATURES)
    drivers = [
        " · ".join(per_resident_top_drivers(X.iloc[i], importances)) or "Stable indicators"
        for i in range(len(X))
    ]

    out = df[["resident_id", "age", "sex", "wing"]].copy()
    out["risk_score"] = risk_score
    out["tier"] = tier
    out["top_drivers"] = drivers
    out["hospitalized_72h_actual"] = y.values  # ground truth for backtesting / display
    out = out.sort_values("risk_score", ascending=False).reset_index(drop=True)
    out.to_csv(DATA / "risk_scores.csv", index=False)

    # ---- Feature importance ---------------------------------------------
    fi = pd.DataFrame({
        "feature": FEATURES,
        "label": [LABELS[f] for f in FEATURES],
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False)
    fi.to_csv(DATA / "feature_importance.csv", index=False)

    # ---- Save artifacts -------------------------------------------------
    joblib.dump({"model": rf, "scaler": scaler, "features": FEATURES,
                 "p85": float(p85), "p60": float(p60)}, DATA / "model.joblib")

    with (DATA / "model_metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    # ---- Console summary ------------------------------------------------
    print("=" * 60)
    print("PRE-ACUTE SENTINEL — Model Training Summary")
    print("=" * 60)
    print(f"Cohort size:           {len(df):,}")
    print(f"Event rate (72h):      {y.mean():.1%}")
    print(f"Train / test split:    {len(X_train)} / {len(X_test)}")
    print()
    print("Random Forest (production):")
    for k, v in metrics["random_forest"].items():
        print(f"  {k:.<22} {v}")
    print()
    print("Logistic Regression (interpretability companion):")
    for k, v in metrics["logistic_regression"].items():
        print(f"  {k:.<22} {v}")
    print()
    print("Tier distribution across all residents:")
    print(pd.Series(tier).value_counts().to_string())
    print()
    print("Top 5 feature importances:")
    print(fi.head(5).to_string(index=False))
    print()
    print(f"Artifacts written to {DATA}/")


if __name__ == "__main__":
    main()
