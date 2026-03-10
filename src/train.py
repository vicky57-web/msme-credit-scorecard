"""
train.py  —  MSME Credit Scorecard | NPA Prediction Model
==========================================================
Target  : NPA Flag (0 = Repaid, 1 = Defaulted)  ← REAL target
Features: 30 raw financial columns from MSME dataset
Model   : GradientBoostingClassifier
Saves   : npa_model.pkl, npa_imputer.pkl, npa_features.pkl,
          npa_metrics.json, actual_vs_predicted.csv
"""

from __future__ import annotations
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report,
    roc_auc_score, confusion_matrix
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

# ── Logging ──────────────────────────────────────────────────────
LOG = logging.getLogger("train")
LOG.setLevel(logging.INFO)
_h = logging.StreamHandler()
_h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
if not LOG.handlers:
    LOG.addHandler(_h)

# ── Paths ─────────────────────────────────────────────────────────
ROOT_DIR   = Path(__file__).resolve().parent   # = D:\Aadiswan_scorecard\src
MODELS_DIR = ROOT_DIR / "models"               # = D:\Aadiswan_scorecard\src\models
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ── Categorical mappings (same as dataset) ───────────────────────
CAT_MAPS = {
    "Customer Profile": {
        "Corporate (B2B)": 5, "Institutional": 4,
        "Mixed": 3, "Retail (B2C)": 2
    },
    "Industry Outlook": {"Positive": 5, "Stable": 3, "Negative": 1},
    "ESG Risk Level":   {"Low": 5, "Medium": 3, "High": 1},
    "Legal Compliance Status": {
        "Compliant": 5, "Minor Issues": 3, "Major Issues": 1
    },
    "GST Filing Regularity": {
        "Regular": 5, "Irregular": 3, "Defaulted": 1
    },
    "GST Sales Pattern": {
        "Consistent Growth": 5, "Stable": 4,
        "Seasonal Fluctuation": 3, "Irregular": 2, "Declining": 1
    },
    "Customer Concentration": {
        "Low (<20%)": 5, "Moderate (20-50%)": 3, "High (>50%)": 1
    },
    "Supplier Concentration": {
        "Low (<20%)": 5, "Moderate (20-50%)": 3, "High (>50%)": 1
    },
}

# ── Feature columns (30 raw financial columns) ───────────────────
FEATURE_COLS = [
    "Revenue Growth (%)",
    "EBITDA Margin (%)",
    "ROE (%)",
    "ROCE (%)",
    "Receivable Turnover",
    "DSO (Days)",
    "D/E Ratio",
    "Quick Ratio",
    "Current Ratio",
    "Interest Coverage Ratio",
    "DSR",
    "CIBIL Score",
    "Business Vintage (Years)",
    "Altman Z Score",
    "Piotroski F-Score",
    "Customer Profile",
    "Industry Outlook",
    "ESG Risk Level",
    "Legal Compliance Status",
    "Previous Tax Issues",
    "GST Filing Regularity",
    "GST Sales Pattern",
    "Quarterly Sales Variance (%)",
    "Customer Concentration",
    "Supplier Concentration",
    "Credit to Turnover Ratio",
    "Avg Monthly EOD Balance (Lakhs)",
    "Loan Amount (Lakhs)",
    "Collateral Coverage (%)",
    "Previous Defaults Count",
]

TARGET_COL = "NPA Flag (0=No, 1=Yes)"


def find_excel(root: Path) -> Path | None:
    for p in root.glob("*.xlsx"):
        if "~$" not in p.name:
            return p
    for p in root.glob("*.xls"):
        if "~$" not in p.name:
            return p
    return None


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col, mapping in CAT_MAPS.items():
        if col in df.columns:
            df[col] = df[col].map(lambda v: mapping.get(str(v).strip(), 3)
                                  if isinstance(v, str) else v)
    return df


def main():
    # ── Find dataset ─────────────────────────────────────────────
    excel_path = find_excel(ROOT_DIR)
    if not excel_path:
        print("❌ No .xlsx file found in project root.")
        print("   Place MSME_RealStyle_Dataset.xlsx in:", ROOT_DIR)
        sys.exit(1)

    LOG.info("Dataset: %s", excel_path.name)

    # ── Load data ────────────────────────────────────────────────
    try:
        df = pd.read_excel(excel_path, sheet_name="MSME Raw Data")
    except Exception:
        df = pd.read_excel(excel_path)

    LOG.info("Rows loaded: %d", len(df))

    # ── Validate target column ───────────────────────────────────
    if TARGET_COL not in df.columns:
        print(f"❌ Target column '{TARGET_COL}' not found!")
        print("   Available columns:", list(df.columns))
        sys.exit(1)

    # ── Validate feature columns ─────────────────────────────────
    missing_cols = [c for c in FEATURE_COLS if c not in df.columns]
    if missing_cols:
        print(f"⚠️  Missing columns (will be filled with 0): {missing_cols}")
        for c in missing_cols:
            df[c] = 0

    # ── Prepare X and y ──────────────────────────────────────────
    df = encode_categoricals(df)
    X  = df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
    y  = pd.to_numeric(df[TARGET_COL], errors="coerce").astype(int)

    LOG.info("NPA Distribution — 0: %d  |  1: %d  |  Rate: %.1f%%",
             (y == 0).sum(), (y == 1).sum(), y.mean() * 100)

    # ── Impute missing values ────────────────────────────────────
    imputer = SimpleImputer(strategy="median")
    X_imp   = imputer.fit_transform(X)

    # ── Train / Test split ───────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_imp, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Model ────────────────────────────────────────────────────
    model = GradientBoostingClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        random_state=42,
    )

    LOG.info("Training NPA Prediction Model ...")
    model.fit(X_train, y_train)

    # ── Evaluation ───────────────────────────────────────────────
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    cm  = confusion_matrix(y_test, y_pred)

    skf      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_imp, y, cv=skf, scoring="roc_auc")
    cv_mean   = float(np.mean(cv_scores))
    cv_std    = float(np.std(cv_scores))

    print("\n" + "=" * 60)
    print("  NPA PREDICTION MODEL — PERFORMANCE REPORT")
    print("=" * 60)
    print(f"  Dataset    : {excel_path.name}")
    print(f"  Rows       : {len(df)}")
    print(f"  Features   : {len(FEATURE_COLS)}")
    print(f"  NPA Rate   : {y.mean()*100:.1f}%")
    print(f"  Accuracy   : {acc*100:.1f}%  {'✅' if acc > 0.80 else '⚠️'}")
    print(f"  ROC-AUC    : {auc:.4f}  {'✅' if auc > 0.80 else '⚠️'}")
    print(f"  CV AUC     : {cv_mean:.4f} ± {cv_std:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"  FN={cm[1,0]}  TP={cm[1,1]}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Repaid','NPA'])}")
    print("=" * 60)

    # ── Actual vs Predicted CSV ──────────────────────────────────
    full_pred = model.predict(X_imp)
    full_prob = model.predict_proba(X_imp)[:, 1]

    avp_df = pd.DataFrame({
        "Company":          df.get("Company Name", pd.Series(range(len(df)))),
        "Sector":           df.get("Sector", "Unknown"),
        "Actual_NPA":       y.values,
        "Predicted_NPA":    full_pred,
        "NPA_Probability":  np.round(full_prob, 4),
        "Correct":          (y.values == full_pred).astype(int),
    })
    avp_df.to_csv(MODELS_DIR / "actual_vs_predicted.csv", index=False)
    LOG.info("Saved: actual_vs_predicted.csv")

    # ── Save model artifacts ─────────────────────────────────────
    joblib.dump(model,       MODELS_DIR / "npa_model.pkl")
    joblib.dump(imputer,     MODELS_DIR / "npa_imputer.pkl")
    joblib.dump(FEATURE_COLS, MODELS_DIR / "npa_features.pkl")

    metrics = {
        "model":      "GradientBoostingClassifier",
        "target":     "NPA Flag (0=Repaid, 1=Defaulted)",
        "dataset":    excel_path.name,
        "n_rows":     int(len(df)),
        "n_features": int(len(FEATURE_COLS)),
        "npa_rate":   float(y.mean()),
        "accuracy":   float(acc),
        "roc_auc":    float(auc),
        "cv_auc_mean": cv_mean,
        "cv_auc_std":  cv_std,
        "features":   FEATURE_COLS,
    }
    (MODELS_DIR / "npa_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    print("\n✅  MODEL SAVED SUCCESSFULLY")
    print(f"    Location: {MODELS_DIR}")
    print("    Files:")
    print("      • npa_model.pkl")
    print("      • npa_imputer.pkl")
    print("      • npa_features.pkl")
    print("      • npa_metrics.json")
    print("      • actual_vs_predicted.csv")
    print("\n🚀  Next: streamlit run src/streamlit_app.py\n")


if __name__ == "__main__":
    main()