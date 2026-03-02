# from __future__ import annotations

# import argparse
# import logging
# from datetime import datetime
# from io import BytesIO
# from pathlib import Path
# from typing import Optional

# import joblib
# import numpy as np
# import pandas as pd

# from common import (
#     standardize_dataframe,
#     ensure_derived_metrics,
#     compute_ahp_score,
#     grade_from_score,
#     ahp_breakdown,
#     get_risk_interpretation,
#     set_sector,
#     CATEGORY_METRICS,
# )
# from mcdm import topsis_score, vikor_score

# LOGS_DIR = Path("logs")
# MODELS_DIR = Path("models")
# OUTPUT_DIR = Path("output")
# LOGS_DIR.mkdir(exist_ok=True)
# OUTPUT_DIR.mkdir(exist_ok=True)

# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s | %(levelname)s | %(message)s",
#     handlers=[
#         logging.FileHandler(LOGS_DIR / f"prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log", encoding="utf-8"),
#         logging.StreamHandler(),
#     ],
# )
# logger = logging.getLogger("predict")

# def load_artifacts():
#     """Load all trained artifacts."""
#     sector_models = joblib.load(MODELS_DIR / "sector_models.pkl")
#     sector_imputers = joblib.load(MODELS_DIR / "sector_imputers.pkl")
#     features = joblib.load(MODELS_DIR / "ahp_features.pkl")
#     sector_configs = joblib.load(MODELS_DIR / "sector_configs.pkl")
#     return sector_models, sector_imputers, features, sector_configs

# def detect_sector(df: pd.DataFrame, sheet_name: str = "") -> str:
#     """Detect sector from sheet name or data."""
#     sheet_lower = sheet_name.lower()
    
#     sector_keywords = {
#         "manufacturing": ["manufacturing", "factory", "production", "industrial"],
#         "services": ["services", "service", "consulting", "logistics"],
#         "healthcare": ["health", "hospital", "pharma", "medical", "clinic"],
#         "it": ["it", "software", "technology", "tech", "digital", "computer"],
#     }
    
#     # Try sheet name first
#     for sector, keywords in sector_keywords.items():
#         if any(k in sheet_lower for k in keywords):
#             return sector
    
#     # Default
#     return "general"

# def predict_single_company(
#     company_data: dict,
#     sector: str,
#     sector_models: dict,
#     sector_imputers: dict,
#     features: list
# ) -> dict:
#     """Predict for a single company with sector-specific model."""
    
#     # Set sector for AHP
#     set_sector(sector)
    
#     # Prepare DataFrame
#     df = pd.DataFrame([company_data])
#     df = standardize_dataframe(df)
#     df = ensure_derived_metrics(df)
    
#     # Ensure all features exist
#     for f in features:
#         if f not in df.columns:
#             df[f] = np.nan
    
#     # Compute AHP score
#     ahp_score = float(compute_ahp_score(df.iloc[0]))
    
#     # Get sector model and imputer
#     model = sector_models.get(sector)
#     imputer = sector_imputers.get(sector)
    
#     if model is None:
#         # Fallback to AHP only
#         hybrid_score = ahp_score
#         ml_score = np.nan
#         logger.warning(f"No model found for sector {sector}, using AHP only")
#     else:
#         # ML prediction
#         X = df[features].apply(pd.to_numeric, errors="coerce")
#         X_imp = imputer.transform(X)
#         ml_score = float(model.predict(X_imp)[0])
        
#         # Hybrid (60% AHP, 40% ML)
#         hybrid_score = 0.60 * ahp_score + 0.40 * ml_score
    
#     # Grade
#     grade, decision, risk_band = grade_from_score(hybrid_score)
    
#     # Get full breakdown
#     breakdown = ahp_breakdown(df.iloc[0])
    
#     return {
#         "company_name": company_data.get("company name", "Unknown"),
#         "sector": sector,
#         "ahp_score": ahp_score,
#         "ml_score": ml_score if model else np.nan,
#         "hybrid_score": hybrid_score,
#         "grade": grade,
#         "decision": decision,
#         "risk_band": risk_band,
#         "risk_interpretation": get_risk_interpretation(hybrid_score),
#         "breakdown": breakdown
#     }

# def main(input_path: str, output_path: Optional[str] = None) -> None:
#     inp = Path(input_path)
#     if not inp.exists():
#         raise FileNotFoundError(f"Input not found: {inp}")
    
#     # Load artifacts
#     sector_models, sector_imputers, features, sector_configs = load_artifacts()
    
#     # Read input
#     sheets = pd.read_excel(inp, sheet_name=None)
#     out_name = output_path or str(OUTPUT_DIR / f"Scorecard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")
    
#     all_results = []
#     all_breakdowns = []
    
#     with pd.ExcelWriter(out_name, engine="openpyxl") as writer:
#         for sheet_name, raw in sheets.items():
#             if raw is None or raw.empty:
#                 continue
            
#             logger.info(f"Processing sheet: {sheet_name}")
            
#             df = standardize_dataframe(raw)
#             df = ensure_derived_metrics(df)
            
#             # Detect sector for this sheet
#             sector = detect_sector(df, sheet_name)
#             logger.info(f"Detected sector: {sector}")
            
#             # Set sector for AHP
#             set_sector(sector)
            
#             # Compute AHP scores
#             df["AHP_Score"] = df.apply(lambda r: float(compute_ahp_score(r)), axis=1)
            
#             # Get sector model and imputer
#             model = sector_models.get(sector)
#             imputer = sector_imputers.get(sector)
            
#             if model and imputer:
#                 # ML prediction
#                 X = df[features].apply(pd.to_numeric, errors="coerce")
#                 X_imp = imputer.transform(X)
#                 df["ML_Score"] = model.predict(X_imp).astype(float)
#                 df["Hybrid_Score"] = (0.60 * df["AHP_Score"]) + (0.40 * df["ML_Score"])
#             else:
#                 # Fallback to AHP only
#                 df["ML_Score"] = np.nan
#                 df["Hybrid_Score"] = df["AHP_Score"]
            
#             # Grading
#             g = df["Hybrid_Score"].apply(lambda s: grade_from_score(float(s)))
#             df["Grade"] = g.map(lambda t: t[0])
#             df["Decision"] = g.map(lambda t: t[1])
#             df["Risk_Band"] = g.map(lambda t: t[2])
            
#             # TOPSIS/VIKOR (optional)
#             try:
#                 numeric_block = df[features].apply(pd.to_numeric, errors="coerce")
#                 w = {c: 1.0 for c in numeric_block.columns}
#                 df["TOPSIS"] = topsis_score(numeric_block, w).values
#                 df["VIKOR"] = vikor_score(numeric_block, w).values
#             except Exception as e:
#                 logger.warning(f"TOPSIS/VIKOR failed: {e}")
#                 df["TOPSIS"] = np.nan
#                 df["VIKOR"] = np.nan
            
#             # Scorecard output
#             base_cols = [
#                 "company name", "AHP_Score", "ML_Score", "Hybrid_Score",
#                 "Grade", "Decision", "Risk_Band", "TOPSIS", "VIKOR"
#             ]
#             base_cols = [c for c in base_cols if c in df.columns]
            
#             scorecard = df[base_cols].copy()
#             scorecard = scorecard.sort_values("Hybrid_Score", ascending=False).reset_index(drop=True)
#             scorecard.insert(0, "Rank", range(1, len(scorecard) + 1))
#             scorecard.insert(1, "Sector", sector)
            
#             # Save sheet
#             sheet_safe = sheet_name.replace(" ", "_").replace("/", "_")[:25]
#             scorecard.to_excel(writer, sheet_name=f"Scorecard_{sheet_safe}"[:31], index=False)
            
#             # Add to summary
#             tmp = scorecard.copy()
#             tmp.insert(0, "Source_Sheet", sheet_name)
#             all_results.append(tmp)
            
#             # Save individual breakdowns
#             for idx, row in df.iterrows():
#                 breakdown = ahp_breakdown(row)
#                 breakdown_df = pd.DataFrame([
#                     {
#                         "Company": row.get("company name", f"Company_{idx}"),
#                         "Sector": sector,
#                         "Category": cat,
#                         "Category_Score": v["CategoryScore"],
#                         "Category_Weight": v["CategoryWeight"],
#                         "Contribution": v["Contribution"]
#                     }
#                     for cat, v in breakdown.items() if cat != "TotalScore"
#                 ])
#                 all_breakdowns.append(breakdown_df)
        
#         # Summary sheet
#         if all_results:
#             summary = pd.concat(all_results, ignore_index=True)
#             summary = summary.sort_values("Hybrid_Score", ascending=False).reset_index(drop=True)
#             summary.insert(0, "Overall_Rank", range(1, len(summary) + 1))
#             summary.to_excel(writer, sheet_name="Summary_All", index=False)
        
#         # Breakdown sheet
#         if all_breakdowns:
#             breakdown_all = pd.concat(all_breakdowns, ignore_index=True)
#             breakdown_all.to_excel(writer, sheet_name="Category_Breakdown", index=False)
    
#     logger.info("✅ Saved output: %s", out_name)
#     print(f"\n✅ Scorecard generated: {out_name}")

# if __name__ == "__main__":
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--input", required=True, help="Input Excel path")
#     ap.add_argument("--output", required=False, help="Output Excel path")
#     args = ap.parse_args()
#     main(args.input, args.output)




"""
predict.py  ─  MSME Credit Scorecard  |  Batch Prediction Pipeline
===================================================================
Run:  python predict.py --input data.xlsx [--output output/result.xlsx]

Senior Requirements Covered:
  A. Multi-parameter + weighted score
  B. Industry bifurcation (sector-aware AHP)
  C. Actual vs Predicted comparison (separate sheet)
  D. Statistical validation (MAE, RMSE, R² per sheet)
  E. High-Risk / Bankruptcy triggers (red flags sheet)
  F. ML-based + AHP hybrid scoring
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from common import (
    CATEGORY_METRICS,
    SECTOR_CATEGORY_WEIGHTS,
    ahp_breakdown,
    build_actual_vs_predicted,
    categorical_mappings,
    compute_ahp_score,
    compute_model_statistics,
    detect_red_flags,
    ensure_derived_metrics,
    get_risk_interpretation,
    grade_from_score,
    is_auto_reject,
    normalize_colname,
    safe_sheet_name,
    set_sector,
    standardize_dataframe,
)
from mcdm import topsis_score, vikor_score

# ─── Paths ─────────────────────────────────────────────────────────
_SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR    = _SCRIPT_DIR.parent if _SCRIPT_DIR.name.lower() == "src" else _SCRIPT_DIR
MODELS_DIR  = _SCRIPT_DIR / "models"
OUTPUT_DIR  = _SCRIPT_DIR / "output"
LOGS_DIR    = _SCRIPT_DIR / "logs"
for d in [MODELS_DIR, OUTPUT_DIR, LOGS_DIR]:
    d.mkdir(exist_ok=True)

_TS = datetime.now().strftime("%Y%m%d_%H%M%S")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / f"prediction_{_TS}.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
LOG = logging.getLogger("predict")


# ═══════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════

def load_artifacts() -> Tuple:
    """Load trained model artifacts. Raise if missing."""
    mp = MODELS_DIR / "ahp_prediction_model.pkl"
    ip = MODELS_DIR / "ahp_imputer.pkl"
    fp = MODELS_DIR / "ahp_features.pkl"
    missing = [p.name for p in [mp, ip, fp] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing model artifacts: {missing}\n"
            "Run  python train.py  first."
        )
    return joblib.load(mp), joblib.load(ip), joblib.load(fp)


def detect_sector(sheet_name: str) -> str:
    """Detect sector from sheet name keywords. (Req B)"""
    n = sheet_name.lower()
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


def _safe_write(writer: pd.ExcelWriter, df: pd.DataFrame, name: str) -> None:
    sname = safe_sheet_name(name)
    if not df.empty:
        df.to_excel(writer, sheet_name=sname, index=False)


# ═══════════════════════════════════════════════════════════════════
# PER-SHEET PROCESSING
# ═══════════════════════════════════════════════════════════════════

def process_sheet(
    sheet_name: str,
    raw_df: pd.DataFrame,
    model,
    imputer,
    features: List[str],
) -> Dict[str, pd.DataFrame]:
    """
    Process one sheet → returns dict of DataFrames to write as Excel sheets.
    Keys: scorecard, comparison, red_flags, breakdown
    """
    LOG.info("Processing sheet: %s", sheet_name)

    # ── Standardize ──────────────────────────────────────────────
    df = standardize_dataframe(raw_df)
    if df.empty:
        LOG.warning("  Empty after cleaning: %s", sheet_name)
        return {}

    df = ensure_derived_metrics(df)

    # ── Sector detection (Req B) ──────────────────────────────────
    sector = detect_sector(sheet_name)
    set_sector(sector)
    LOG.info("  Sector: %s", sector)

    # ── AHP scores (Req A + B) ────────────────────────────────────
    df["AHP_Score"] = df.apply(lambda r: float(compute_ahp_score(r)), axis=1)

    # ── ML scores (Req F) ─────────────────────────────────────────
    df_ml = map_categoricals(df.copy())
    for f in features:
        if f not in df_ml.columns:
            df_ml[f] = np.nan

    X     = df_ml[features].apply(pd.to_numeric, errors="coerce")
    X_imp = imputer.transform(X)
    df["ML_Score"] = model.predict(X_imp).astype(float)

    # ── Hybrid score (Req F) ──────────────────────────────────────
    df["Hybrid_Score"] = 0.60 * df["AHP_Score"] + 0.40 * df["ML_Score"]

    # ── Grading ───────────────────────────────────────────────────
    graded = df["Hybrid_Score"].apply(lambda s: grade_from_score(float(s)))
    df["Grade"]    = [g[0] for g in graded]
    df["Decision"] = [g[1] for g in graded]
    df["Risk_Band"]= [g[2] for g in graded]
    df["Risk_Interpretation"] = df["Hybrid_Score"].apply(get_risk_interpretation)
    df["Sector"]   = sector

    # ── TOPSIS / VIKOR ────────────────────────────────────────────
    try:
        nb = df_ml[features].apply(pd.to_numeric, errors="coerce")
        w  = {c: 1.0 for c in nb.columns}
        df["TOPSIS"] = topsis_score(nb, w).values
        df["VIKOR"]  = vikor_score(nb, w).values
    except Exception as e:
        LOG.warning("  TOPSIS/VIKOR failed: %s", e)
        df["TOPSIS"] = np.nan
        df["VIKOR"]  = np.nan

    # ── Auto-reject check (Req E) ─────────────────────────────────
    auto_rej = df.apply(lambda r: is_auto_reject(r)[0], axis=1)
    auto_msg = df.apply(lambda r: is_auto_reject(r)[1], axis=1)
    df["Auto_Reject"] = auto_rej
    # Override grade for auto-rejects
    df.loc[auto_rej, "Decision"]  = "REJECT"
    df.loc[auto_rej, "Grade"]     = "D"
    df.loc[auto_rej, "Risk_Band"] = "REJECT"

    # ── Scorecard sheet ───────────────────────────────────────────
    base_cols = [
        "company name", "Sector", "AHP_Score", "ML_Score",
        "Hybrid_Score", "Grade", "Decision", "Risk_Band",
        "TOPSIS", "VIKOR", "Auto_Reject",
    ]
    base_cols = [c for c in base_cols if c in df.columns]
    scorecard = (
        df[base_cols].copy()
        .sort_values("Hybrid_Score", ascending=False)
        .reset_index(drop=True)
    )
    scorecard.insert(0, "Rank", range(1, len(scorecard) + 1))

    # ── Actual vs Predicted (Req C) ───────────────────────────────
    avp = build_actual_vs_predicted(df, model, imputer, features)
    avp.insert(0, "Sector", sector)

    # ── Statistical validation (Req D) ───────────────────────────
    stats_rows = []
    if not avp.empty and "Actual_AHP" in avp.columns and "Predicted_ML" in avp.columns:
        s = compute_model_statistics(
            avp["Actual_AHP"].astype(float),
            avp["Predicted_ML"].astype(float),
        )
        stats_rows.append({
            "Sheet":     sheet_name,
            "Sector":    sector,
            "N_Companies": s["n"],
            "R2":        round(s["r2"],  4),
            "MAE":       round(s["mae"], 4),
            "RMSE":      round(s["rmse"],4),
            "MAPE_%":    round(s["mape"],2),
            "Rating":    "EXCELLENT" if s["r2"] > 0.8 else ("GOOD" if s["r2"] > 0.6 else "FAIR"),
        })

    stats_df = pd.DataFrame(stats_rows)

    # ── Red flags sheet (Req E) ───────────────────────────────────
    rf_rows = []
    for _, row in df.iterrows():
        flags = detect_red_flags(row)
        if flags:
            for f in flags:
                rf_rows.append({
                    "Company":  row.get("company name", "Unknown"),
                    "Sector":   sector,
                    "Trigger":  f["trigger"],
                    "Severity": f["severity"],
                    "Message":  f["message"],
                    "Column":   f["column"],
                    "Value":    f["value"],
                })
    flags_df = pd.DataFrame(rf_rows)

    # ── Per-metric AHP breakdown ──────────────────────────────────
    bd_rows = []
    for _, row in df.iterrows():
        bd = ahp_breakdown(row)
        for cat, v in bd.items():
            if cat == "TotalScore":
                continue
            bd_rows.append({
                "Company":         row.get("company name", "Unknown"),
                "Sector":          sector,
                "Category":        cat,
                "Category_Score":  round(v["CategoryScore"],    4),
                "Category_Weight": round(v["CategoryWeight"],   4),
                "Contribution":    round(v["Contribution"],      4),
            })
    bd_df = pd.DataFrame(bd_rows)

    return {
        "scorecard":  scorecard,
        "comparison": avp,
        "statistics": stats_df,
        "red_flags":  flags_df,
        "breakdown":  bd_df,
    }


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main(input_path: str, output_path: Optional[str] = None) -> None:
    inp = Path(input_path)
    if not inp.exists():
        raise FileNotFoundError(f"Input not found: {inp}")

    model, imputer, features = load_artifacts()

    try:
        sheets = pd.read_excel(inp, sheet_name=None)
    except Exception as e:
        print(f"❌  Cannot read Excel: {e}")
        sys.exit(1)

    out_file = Path(output_path) if output_path else (
        OUTPUT_DIR / f"Scorecard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    )

    all_scores:  List[pd.DataFrame] = []
    all_avp:     List[pd.DataFrame] = []
    all_stats:   List[pd.DataFrame] = []
    all_flags:   List[pd.DataFrame] = []
    all_bd:      List[pd.DataFrame] = []

    with pd.ExcelWriter(str(out_file), engine="openpyxl") as writer:
        for sheet_name, raw_df in sheets.items():
            if raw_df is None or raw_df.empty:
                continue

            results = process_sheet(sheet_name, raw_df, model, imputer, features)
            if not results:
                continue

            # Per-sheet sheets
            _safe_write(writer, results["scorecard"],  f"Score_{sheet_name[:24]}")
            _safe_write(writer, results["comparison"], f"AvP_{sheet_name[:26]}")
            _safe_write(writer, results["red_flags"],  f"Flags_{sheet_name[:24]}")

            # Accumulate
            sc  = results["scorecard"].copy()
            sc.insert(0, "Source_Sheet", sheet_name)
            all_scores.append(sc)

            for key, lst in [
                ("comparison", all_avp),
                ("statistics", all_stats),
                ("red_flags",  all_flags),
                ("breakdown",  all_bd),
            ]:
                d = results[key].copy()
                if not d.empty:
                    d.insert(0, "Source_Sheet", sheet_name)
                    lst.append(d)

        # ── Summary sheets ───────────────────────────────────────
        if all_scores:
            summary = (
                pd.concat(all_scores, ignore_index=True)
                .sort_values("Hybrid_Score", ascending=False)
                .reset_index(drop=True)
            )
            summary.insert(0, "Overall_Rank", range(1, len(summary) + 1))
            _safe_write(writer, summary, "Summary_All")

        if all_avp:
            _safe_write(writer, pd.concat(all_avp, ignore_index=True), "ActualVsPredicted")

        if all_stats:
            _safe_write(writer, pd.concat(all_stats, ignore_index=True), "Model_Statistics")

        if all_flags:
            rf_all = pd.concat(all_flags, ignore_index=True)
            rf_all = rf_all.sort_values(
                "Severity",
                key=lambda s: s.map({"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}).fillna(0),
                ascending=False,
            )
            _safe_write(writer, rf_all, "All_RedFlags")

        if all_bd:
            _safe_write(writer, pd.concat(all_bd, ignore_index=True), "Category_Breakdown")

    LOG.info("✅  Output saved: %s", out_file)
    print(f"\n✅  Scorecard generated: {out_file}")

    # Summary print
    if all_scores:
        merged = pd.concat(all_scores, ignore_index=True)
        grade_dist = merged["Grade"].value_counts().to_dict() if "Grade" in merged.columns else {}
        print("\n  Grade Distribution:")
        for g in ["A", "B", "C", "D", "NA"]:
            n = grade_dist.get(g, 0)
            if n:
                print(f"    {g}: {n}")
        if all_flags:
            crit = pd.concat(all_flags, ignore_index=True)
            nc   = int((crit.get("Severity", pd.Series()) == "CRITICAL").sum())
            print(f"\n  Red Flags: {len(crit)} total  |  CRITICAL: {nc}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MSME Credit Scorecard — Batch Prediction")
    ap.add_argument("--input",  required=True,  help="Input Excel path")
    ap.add_argument("--output", required=False, help="Output Excel path (optional)")
    args = ap.parse_args()
    main(args.input, args.output)