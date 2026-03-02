# from __future__ import annotations
# import json
# import logging
# from pathlib import Path
# import joblib
# import numpy as np
# import pandas as pd
# from sklearn.impute import SimpleImputer
# from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# from sklearn.model_selection import KFold, cross_val_score, train_test_split

# try:
#     from xgboost import XGBRegressor
#     USE_XGB = True
# except Exception:
#     from sklearn.ensemble import GradientBoostingRegressor
#     USE_XGB = False

# from common import (
#     clean_one_sheet_df,
#     compute_ahp_score,
#     compute_gst_seasonality,
#     normalize_colname,
#     category_metrics,
#     categorical_mappings,
# )

# LOG = logging.getLogger("train")
# LOG.setLevel(logging.INFO)
# handler = logging.StreamHandler()
# handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
# if not LOG.handlers:
#     LOG.addHandler(handler)

# ROOT_DIR = Path(__file__).resolve().parents[1]
# MODELS_DIR = ROOT_DIR / "models"
# MODELS_DIR.mkdir(exist_ok=True)

# def find_first_excel(root: Path) -> Path | None:
#     for p in root.glob("*.xlsx"):
#         if "~$" not in p.name:
#             return p
#     for p in root.glob("*.xls"):
#         if "~$" not in p.name:
#             return p
#     return None

# def _map_categoricals_to_numeric(df: pd.DataFrame) -> pd.DataFrame:
#     for col, mapping in categorical_mappings.items():
#         c = normalize_colname(col)
#         if c in df.columns:
#             df[c] = df[c].map(lambda v: mapping.get(v, 3) if isinstance(v, str) else v)
#     return df

# def main():
#     excel_path = find_first_excel(ROOT_DIR)
#     if not excel_path:
#         print("❌ No .xlsx or .xls found in project root.")
#         print(f"📁 Searched in: {ROOT_DIR}")
#         print("\nFix:")
#         print("1. Place your Excel file in the project root folder")
#         print("2. Ensure filename ends with .xlsx or .xls")
#         print("3. File should contain columns: Company Name, Revenue Growth, etc.")
#         return

#     LOG.info("Dataset: %s", excel_path.name)

#     try:
#         sheets = pd.read_excel(excel_path, sheet_name=None)
#     except Exception as e:
#         print(f"❌ Failed to read Excel file: {e}")
#         print("\nFix:")
#         print("1. Ensure Excel file is not open in another program")
#         print("2. Check file is not corrupted")
#         print("3. Install openpyxl: pip install openpyxl")
#         return

#     all_rows = []

#     for sheet_name, raw_df in sheets.items():
#         d = clean_one_sheet_df(raw_df, sheet_name)
#         if d is None or d.empty:
#             LOG.warning("Skipping empty/unusable sheet: %s", sheet_name)
#             continue
#         all_rows.append(d)

#     if not all_rows:
#         print("❌ No usable rows found in Excel sheets.")
#         print("\nFix:")
#         print("1. Check Excel has data rows (not just headers)")
#         print("2. Ensure 'Company Name' column exists")
#         print("3. Verify at least one numeric metric column exists")
#         return

#     data = pd.concat(all_rows, ignore_index=True)
#     data.columns = [normalize_colname(c) for c in data.columns]

#     if "gst seasonality" not in data.columns:
#         data["gst seasonality"] = data.apply(lambda r: compute_gst_seasonality(r), axis=1)

#     LOG.info("Computing AHP target scores for %d rows...", len(data))
#     data["target_score"] = data.apply(lambda r: float(compute_ahp_score(r)), axis=1)

#     feature_cols = sorted(list(set(sum(category_metrics.values(), []))))

#     for c in feature_cols:
#         if c not in data.columns:
#             data[c] = np.nan

#     X = data[feature_cols].copy()
#     X = _map_categoricals_to_numeric(X)
#     X = X.apply(pd.to_numeric, errors="coerce")

#     y = pd.to_numeric(data["target_score"], errors="coerce")

#     if y.isna().all():
#         print("❌ All target scores are NaN. Cannot train model.")
#         print("\nFix:")
#         print("1. Check that Excel has valid numeric data")
#         print("2. Verify compute_ahp_score() is working")
#         return

#     imputer = SimpleImputer(strategy="median", keep_empty_features=True)
#     X_imp = imputer.fit_transform(X)

#     X_train, X_test, y_train, y_test = train_test_split(
#         X_imp, y, test_size=0.2, random_state=42
#     )

#     if USE_XGB:
#         model = XGBRegressor(
#             n_estimators=400,
#             max_depth=4,
#             learning_rate=0.06,
#             subsample=0.9,
#             colsample_bytree=0.9,
#             reg_lambda=1.0,
#             random_state=42,
#             n_jobs=-1,
#         )
#         model_name = "XGBRegressor"
#     else:
#         model = GradientBoostingRegressor(
#             n_estimators=400,
#             max_depth=4,
#             learning_rate=0.06,
#             random_state=42
#         )
#         model_name = "GradientBoostingRegressor"

#     LOG.info("Training model: %s", model_name)
#     model.fit(X_train, y_train)

#     y_pred = model.predict(X_test)
#     r2 = float(r2_score(y_test, y_pred))
#     mae = float(mean_absolute_error(y_test, y_pred))
#     rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

#     kf = KFold(n_splits=5, shuffle=True, random_state=42)
#     cv_scores = cross_val_score(model, X_imp, y, cv=kf, scoring="r2")
#     cv_scores = [float(s) for s in cv_scores]
#     cv_mean = float(np.mean(cv_scores))
#     cv_std = float(np.std(cv_scores))

#     print("\n" + "="*60)
#     print("📊 MODEL PERFORMANCE METRICS")
#     print("="*60)
#     print(f"R² Score:        {r2:.4f}  {'✅' if r2 > 0.8 else '⚠️'}")
#     print(f"MAE:             {mae:.4f}")
#     print(f"RMSE:            {rmse:.4f}")
#     print(f"\n5-Fold CV R²:    {', '.join([f'{s:.4f}' for s in cv_scores])}")
#     print(f"CV Mean ± Std:   {cv_mean:.4f} ± {cv_std:.4f}")
#     print("="*60)

#     joblib.dump(model, MODELS_DIR / "ahp_prediction_model.pkl")
#     joblib.dump(imputer, MODELS_DIR / "ahp_imputer.pkl")
#     joblib.dump(feature_cols, MODELS_DIR / "ahp_features.pkl")

#     metrics = {
#         "model": model_name,
#         "r2": r2,
#         "mae": mae,
#         "rmse": rmse,
#         "cv_scores": cv_scores,
#         "cv_mean": cv_mean,
#         "cv_std": cv_std,
#         "n_rows": int(len(data)),
#         "n_features": int(len(feature_cols)),
#         "dataset": excel_path.name,
#         "features": feature_cols,
#     }

#     (MODELS_DIR / "model_metrics.json").write_text(
#         json.dumps(metrics, indent=2), encoding="utf-8"
#     )

#     print("\n✅ MODEL SAVED SUCCESSFULLY")
#     print(f"📁 Location: {MODELS_DIR}")
#     print("\nSaved files:")
#     print("  • ahp_prediction_model.pkl")
#     print("  • ahp_imputer.pkl")
#     print("  • ahp_features.pkl")
#     print("  • model_metrics.json")
#     print("\n🚀 Next step: Run Streamlit")
#     print("   Command: streamlit run streamlit_app.py\n")

# if __name__ == "__main__":
#     main()


"""
train.py  ─  MSME Credit Scorecard  |  Training Pipeline
=========================================================
Run:  python train.py
  - Reads all sheets from first .xlsx in project root
  - Computes AHP target scores (sector-aware)
  - Trains XGBoost (or GBR fallback)
  - Saves models/ + model_metrics.json
  - Prints Actual vs Predicted comparison (Req C + D)
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

try:
    from xgboost import XGBRegressor
    _MODEL_NAME = "XGBRegressor"
    def _make_model():
        return XGBRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.06,
            subsample=0.9, colsample_bytree=0.9,
            objective="reg:squarederror", tree_method="hist",
            verbosity=0, random_state=42, n_jobs=-1,
        )
except ImportError:
    from sklearn.ensemble import GradientBoostingRegressor
    _MODEL_NAME = "GradientBoostingRegressor"
    def _make_model():
        return GradientBoostingRegressor(
            n_estimators=200, max_depth=4, learning_rate=0.06, random_state=42
        )

from common import (
    SECTOR_CATEGORY_WEIGHTS,
    categorical_mappings,
    clean_one_sheet_df,
    compute_ahp_score,
    compute_gst_seasonality,
    compute_model_statistics,
    detect_red_flags,
    grade_from_score,
    is_auto_reject,
    normalize_colname,
    set_sector,
)

# ─── Paths ─────────────────────────────────────────────────────────
# train.py lives in src/ — dataset (.xlsx) is in project root (parent)
_SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR    = _SCRIPT_DIR.parent if _SCRIPT_DIR.name.lower() == "src" else _SCRIPT_DIR

# models/ and logs/ stay inside src/ (where pkl files already exist)
MODELS_DIR = _SCRIPT_DIR / "models"
LOGS_DIR   = _SCRIPT_DIR / "logs"
MODELS_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "training.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
LOG = logging.getLogger("train")


# ─── Helpers ───────────────────────────────────────────────────────

def find_first_excel(root: Path) -> Path | None:
    for pat in ("*.xlsx", "*.xls"):
        for p in root.glob(pat):
            if not p.name.startswith("~$"):
                return p
    return None


def detect_sector_from_name(name: str) -> str:
    n = name.lower()
    for sector, kws in {
        "manufacturing": ["manufacturing", "factory", "production", "industrial"],
        "services":      ["services", "service", "consulting", "logistics"],
        "trading":       ["trading", "trade", "wholesale", "retail"],
        "healthcare":    ["health", "hospital", "pharma", "medical"],
        "it":            ["it", "software", "technology", "tech", "digital"],
    }.items():
        if any(k in n for k in kws):
            return sector
    return "general"


def map_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    for col, mapping in categorical_mappings.items():
        c = normalize_colname(col)
        if c in df.columns:
            df[c] = df[c].map(lambda v, m=mapping: m.get(v, 3) if isinstance(v, str) else v)
    return df


# ─── Main ──────────────────────────────────────────────────────────

def main() -> None:
    excel_path = find_first_excel(ROOT_DIR)
    if not excel_path:
        print("❌  No .xlsx found in project root.\n"
              "    Place your dataset Excel in the same folder as train.py and retry.")
        sys.exit(1)

    LOG.info("Dataset: %s", excel_path.name)

    try:
        # Try header=1 first (handles MSME_Credit_Risk_Dataset_COMPLETE.xlsx merged header)
        sheets_h1 = pd.read_excel(excel_path, sheet_name=None, header=1)
        sheets_h0 = pd.read_excel(excel_path, sheet_name=None, header=0)
    except Exception as e:
        print(f"❌  Cannot read Excel: {e}\n    Is the file open in another program?")
        sys.exit(1)

    all_rows = []
    for sheet_name in sheets_h1:
        raw_h1 = sheets_h1[sheet_name]
        raw_h0 = sheets_h0[sheet_name]

        # Choose the right header: if header=1 gives more valid numeric columns, use it
        # Simple heuristic: which has more columns with recognizable names
        from common import normalize_colname as _ncn
        h1_cols = [_ncn(c) for c in raw_h1.columns]
        h0_cols = [_ncn(c) for c in raw_h0.columns]
        useful = {"revenue growth","ebitda margin","roe","roce","dso","quick ratio","current ratio"}
        h1_score = sum(1 for c in h1_cols if c in useful)
        h0_score = sum(1 for c in h0_cols if c in useful)
        raw_df = raw_h1 if h1_score >= h0_score else raw_h0

        # Skip non-data sheets
        if sheet_name in {"AHP Scoring Framework", "Data Dictionary", "Summary & Stats",
                          "Summary_All", "ActualVsPredicted", "Model_Statistics"}:
            LOG.info("  Skipping metadata sheet: %s", sheet_name)
            continue

        d = clean_one_sheet_df(raw_df, sheet_name)
        if d is None or d.empty:
            LOG.warning("  Skipping (no usable data): %s", sheet_name)
            continue

        # Per-row sector from 'Sector Tag' column (if present)
        if "sector" in d.columns:
            d["_sector"] = d["sector"].apply(
                lambda s: detect_sector_from_name(str(s)) if pd.notna(s) else "general"
            )
        else:
            d["_sector"] = detect_sector_from_name(sheet_name)

        LOG.info("Sheet: %-35s  Rows: %d  Sectors: %s",
                 sheet_name, len(d),
                 str(d["_sector"].value_counts().to_dict()) if "_sector" in d.columns else "general")
        all_rows.append(d)

    if not all_rows:
        print("❌  No usable rows. Ensure 'Company Name' column exists in your Excel.")
        sys.exit(1)

    data = pd.concat(all_rows, ignore_index=True)
    data.columns = [normalize_colname(c) for c in data.columns]

    # Derived feature
    if "gst seasonality" not in data.columns:
        data["gst seasonality"] = data.apply(compute_gst_seasonality, axis=1)

    # Per-row AHP (use row's own sector)
    LOG.info("Computing AHP target scores for %d rows …", len(data))

    def _ahp_with_sector(row):
        # Use per-row sector from 'sector' column if available, else _sector
        row_sector = str(row.get("sector", row.get("_sector", "general")))
        set_sector(row_sector)
        return float(compute_ahp_score(row))

    data["target_score"] = data.apply(_ahp_with_sector, axis=1)
    set_sector("general")  # reset

    # ── Red-flag summary  (Req E) ─────────────────────────────────
    rf_counts = {}
    for _, row in data.iterrows():
        flags = detect_red_flags(row)
        auto, _ = is_auto_reject(row)
        company = str(row.get("company name", "Unknown"))
        if flags:
            rf_counts[company] = {
                "flags":        len(flags),
                "auto_reject":  auto,
                "top_flag":     flags[0]["message"],
            }

    if rf_counts:
        LOG.info("Red-flag summary:")
        for co, info in rf_counts.items():
            LOG.info("  %-40s  flags=%d  auto_reject=%s", co, info["flags"], info["auto_reject"])

    # Feature columns
    skip_cols  = {"company name", "source_sheet", "target_score", "_sector"}
    feature_cols = sorted([c for c in data.columns if c not in skip_cols])

    X = data[feature_cols].copy()
    X = map_categoricals(X)
    X = X.apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(data["target_score"], errors="coerce")

    if y.isna().all():
        print("❌  All target scores are NaN. Check your data quality.")
        sys.exit(1)

    imputer  = SimpleImputer(strategy="median")
    X_imp    = imputer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_imp, y, test_size=0.2, random_state=42
    )

    model = _make_model()
    LOG.info("Training %s …", _MODEL_NAME)
    model.fit(X_train, y_train)

    # ── Evaluation  (Req C + D) ───────────────────────────────────
    y_pred = model.predict(X_test)
    stats  = compute_model_statistics(
        pd.Series(y_test.values, dtype=float),
        pd.Series(y_pred,        dtype=float),
    )

    kf       = KFold(n_splits=min(5, max(2, len(data))), shuffle=True, random_state=42)
    cv_raw   = cross_val_score(model, X_imp, y, cv=kf, scoring="r2")
    cv_scores = [float(s) for s in cv_raw]
    cv_mean   = float(np.mean(cv_scores))
    cv_std    = float(np.std(cv_scores))

    # ── Actual vs Predicted table  (Req C) ────────────────────────
    full_pred = model.predict(X_imp)
    avp_df    = pd.DataFrame({
        "Company":        data["company name"].fillna("Unknown").astype(str).values,
        "Sector":         data["_sector"].fillna("general").astype(str).values,
        "Actual_AHP":     np.round(y.values, 4),
        "Predicted_ML":   np.round(full_pred, 4),
        "Abs_Difference": np.round(np.abs(y.values - full_pred), 4),
    })
    avp_df["Actual_Grade"]    = avp_df["Actual_AHP"].apply(lambda s: grade_from_score(float(s))[0])
    avp_df["Predicted_Grade"] = avp_df["Predicted_ML"].apply(lambda s: grade_from_score(float(s))[0])
    avp_df.to_csv(MODELS_DIR / "actual_vs_predicted.csv", index=False)

    # ── Print results ─────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  MODEL PERFORMANCE REPORT  (Req D)")
    print("=" * 65)
    print(f"  Model:           {_MODEL_NAME}")
    print(f"  Dataset:         {excel_path.name}")
    print(f"  Rows used:       {len(data)}")
    print(f"  Features:        {len(feature_cols)}")
    print(f"  R²:              {stats['r2']:.4f}  {'✅' if stats['r2'] > 0.80 else '⚠️'}")
    print(f"  MAE:             {stats['mae']:.4f}")
    print(f"  RMSE:            {stats['rmse']:.4f}")
    print(f"  MAPE:            {stats['mape']:.2f}%")
    print(f"  CV R² Mean±Std:  {cv_mean:.4f} ± {cv_std:.4f}")
    print("=" * 65)

    # Sector breakdown (Req B)
    print("\n  SECTOR BREAKDOWN")
    for sector in SECTOR_CATEGORY_WEIGHTS:
        n = int((data["_sector"] == sector).sum())
        if n:
            print(f"  {sector:<20} {n} companies")

    # Red flags (Req E)
    if rf_counts:
        auto_rejects = [co for co, i in rf_counts.items() if i["auto_reject"]]
        print(f"\n  RED FLAGS: {len(rf_counts)} companies flagged  |  Auto-reject: {len(auto_rejects)}")
        for co in auto_rejects[:5]:
            print(f"    ⛔  {co}")

    print(f"\n  Actual vs Predicted saved: {MODELS_DIR / 'actual_vs_predicted.csv'}")

    # ── Save artifacts ────────────────────────────────────────────
    joblib.dump(model,        MODELS_DIR / "ahp_prediction_model.pkl")
    joblib.dump(imputer,      MODELS_DIR / "ahp_imputer.pkl")
    joblib.dump(feature_cols, MODELS_DIR / "ahp_features.pkl")

    metrics = {
        "model":        _MODEL_NAME,
        "r2":           stats["r2"],
        "mae":          stats["mae"],
        "rmse":         stats["rmse"],
        "mape":         stats["mape"],
        "cv_scores":    cv_scores,
        "cv_mean":      cv_mean,
        "cv_std":       cv_std,
        "n_rows":       int(len(data)),
        "n_features":   int(len(feature_cols)),
        "features":     feature_cols,
        "dataset":      excel_path.name,
        "red_flags":    len(rf_counts),
        "auto_rejects": len([c for c, i in rf_counts.items() if i["auto_reject"]]),
    }
    (MODELS_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n✅  ARTIFACTS SAVED")
    print(f"    {MODELS_DIR}/")
    print("      ahp_prediction_model.pkl")
    print("      ahp_imputer.pkl")
    print("      ahp_features.pkl")
    print("      model_metrics.json")
    print("      actual_vs_predicted.csv")
    print("\n🚀  Next:  streamlit run streamlit_app.py\n")


if __name__ == "__main__":
    main()