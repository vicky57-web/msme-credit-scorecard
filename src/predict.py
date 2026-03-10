"""
predict.py  ─  MSME Credit Scorecard  |  Batch Prediction Pipeline
===================================================================
Run:  python predict.py --input data.xlsx [--output output/result.xlsx]

Hybrid Scoring:
  NPA model available:  Hybrid = 50% AHP + 30% ML + 20% NPA
  NPA model missing:    Hybrid = 60% AHP + 40% ML

Senior Requirements Covered:
  A. Multi-parameter + weighted score
  B. Industry bifurcation (sector-aware AHP)
  C. Actual vs Predicted comparison
  D. Statistical validation (MAE, RMSE, R²)
  E. High-Risk / Bankruptcy triggers (red flags)
  F. ML-based + AHP + NPA hybrid scoring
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
# MODEL LOADING — AHP (required) + NPA (optional)
# ═══════════════════════════════════════════════════════════════════

def load_artifacts() -> Tuple:
    """
    Load AHP model (required) + NPA model (optional).
    Returns: ahp_model, ahp_imputer, ahp_features, npa_model, npa_imputer, npa_features
    """
    # AHP — required
    mp = MODELS_DIR / "ahp_prediction_model.pkl"
    ip = MODELS_DIR / "ahp_imputer.pkl"
    fp = MODELS_DIR / "ahp_features.pkl"
    missing = [p.name for p in [mp, ip, fp] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing AHP model artifacts: {missing}\n"
            "Run  python train.py  first."
        )
    ahp_model   = joblib.load(mp)
    ahp_imputer = joblib.load(ip)
    ahp_feats   = joblib.load(fp)

    # NPA — optional
    npa_model = npa_imputer = npa_feats = None
    nmp = MODELS_DIR / "npa_model.pkl"
    nip = MODELS_DIR / "npa_imputer.pkl"
    nfp = MODELS_DIR / "npa_features.pkl"
    if nmp.exists() and nip.exists() and nfp.exists():
        try:
            npa_model   = joblib.load(nmp)
            npa_imputer = joblib.load(nip)
            npa_feats   = joblib.load(nfp)
            LOG.info("✅ NPA model loaded — 3-way hybrid active (50% AHP + 30% ML + 20% NPA)")
        except Exception as e:
            LOG.warning("NPA model load failed: %s", e)
    else:
        LOG.info("ℹ️  NPA model not found — standard hybrid (60% AHP + 40% ML)")

    return ahp_model, ahp_imputer, ahp_feats, npa_model, npa_imputer, npa_feats


# ═══════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════

def detect_sector(sheet_name: str) -> str:
    n = sheet_name.lower()
    for sector, kws in {
        "manufacturing": ["manufacturing","factory","production","industrial"],
        "services":      ["services","service","consulting","logistics"],
        "trading":       ["trading","trade","wholesale","retail"],
        "healthcare":    ["health","hospital","pharma","medical"],
        "it":            ["it","software","technology","tech","digital"],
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
# HYBRID SCORE CALCULATION
# ═══════════════════════════════════════════════════════════════════

def compute_hybrid_scores(
    df: pd.DataFrame,
    ahp_model, ahp_imputer, ahp_features: List[str],
    npa_model,  npa_imputer,  npa_features:  Optional[List[str]],
) -> pd.DataFrame:
    """
    Adds AHP_Score, ML_Score, NPA_Prob, NPA_Score, Hybrid_Score columns.

    Formula:
        NPA available:  Hybrid = 0.50×AHP + 0.30×ML + 0.20×NPA_score
        NPA missing:    Hybrid = 0.60×AHP + 0.40×ML
    """
    # ── AHP Score (rule-based) ────────────────────────────────────
    df["AHP_Score"] = df.apply(lambda r: float(compute_ahp_score(r)), axis=1)

    # ── ML Score (predict AHP from features) ─────────────────────
    df_ml = map_categoricals(df.copy())
    for f in ahp_features:
        if f not in df_ml.columns: df_ml[f] = np.nan
    X     = df_ml[ahp_features].apply(pd.to_numeric, errors="coerce")
    X_imp = ahp_imputer.transform(X)
    df["ML_Score"] = ahp_model.predict(X_imp).astype(float)

    # ── NPA Score (optional) ──────────────────────────────────────
    npa_loaded = False
    if npa_model is not None and npa_features is not None:
        try:
            df_npa = map_categoricals(df.copy())
            for f in npa_features:
                if f not in df_npa.columns: df_npa[f] = np.nan
            X_npa     = df_npa[npa_features].apply(pd.to_numeric, errors="coerce")
            X_npa_imp = npa_imputer.transform(X_npa)
            probs      = npa_model.predict_proba(X_npa_imp)[:, 1]  # P(default)
            df["NPA_Prob"]  = probs
            df["NPA_Score"] = (1 - probs) * 5                       # convert to 0-5
            npa_loaded = True
        except Exception as e:
            LOG.warning("NPA scoring failed: %s", e)
            df["NPA_Prob"]  = np.nan
            df["NPA_Score"] = np.nan
    else:
        df["NPA_Prob"]  = np.nan
        df["NPA_Score"] = np.nan

    # ── Hybrid Score ──────────────────────────────────────────────
    if npa_loaded:
        df["Hybrid_Score"] = (0.50 * df["AHP_Score"] +
                              0.30 * df["ML_Score"]  +
                              0.20 * df["NPA_Score"])
        df["Model_Used"] = "AHP 50% + ML 30% + NPA 20%"
    else:
        df["Hybrid_Score"] = 0.60 * df["AHP_Score"] + 0.40 * df["ML_Score"]
        df["Model_Used"]   = "AHP 60% + ML 40%"

    return df


# ═══════════════════════════════════════════════════════════════════
# PER-SHEET PROCESSING
# ═══════════════════════════════════════════════════════════════════

def process_sheet(
    sheet_name: str,
    raw_df: pd.DataFrame,
    ahp_model, ahp_imputer, ahp_features: List[str],
    npa_model,  npa_imputer,  npa_features:  Optional[List[str]],
) -> Dict[str, pd.DataFrame]:
    """
    Process one sheet → returns dict of DataFrames to write as Excel sheets.
    Keys: scorecard, comparison, red_flags, breakdown, statistics
    """
    LOG.info("Processing sheet: %s", sheet_name)

    df = standardize_dataframe(raw_df)
    if df.empty:
        LOG.warning("  Empty after cleaning: %s", sheet_name)
        return {}

    df = ensure_derived_metrics(df)

    # Sector detection
    sector = detect_sector(sheet_name)
    set_sector(sector)
    LOG.info("  Sector: %s", sector)

    # Hybrid scoring
    df = compute_hybrid_scores(df,
                               ahp_model, ahp_imputer, ahp_features,
                               npa_model,  npa_imputer,  npa_features)

    # Grading
    graded = df["Hybrid_Score"].apply(lambda s: grade_from_score(float(s)))
    df["Grade"]    = [g[0] for g in graded]
    df["Decision"] = [g[1] for g in graded]
    df["Risk_Band"]= [g[2] for g in graded]
    df["Risk_Interpretation"] = df["Hybrid_Score"].apply(get_risk_interpretation)
    df["Sector"]   = sector

    # TOPSIS / VIKOR
    try:
        df_ml2 = map_categoricals(df.copy())
        for f in ahp_features:
            if f not in df_ml2.columns: df_ml2[f] = np.nan
        nb = df_ml2[ahp_features].apply(pd.to_numeric, errors="coerce")
        w  = {c: 1.0 for c in nb.columns}
        df["TOPSIS"] = topsis_score(nb, w).values
        df["VIKOR"]  = vikor_score(nb, w).values
    except Exception as e:
        LOG.warning("  TOPSIS/VIKOR failed: %s", e)
        df["TOPSIS"] = np.nan
        df["VIKOR"]  = np.nan

    # Auto-reject override
    auto_rej = df.apply(lambda r: is_auto_reject(r)[0], axis=1)
    auto_msg = df.apply(lambda r: is_auto_reject(r)[1], axis=1)
    df["Auto_Reject"] = auto_rej
    df.loc[auto_rej, "Decision"]  = "REJECT"
    df.loc[auto_rej, "Grade"]     = "D"
    df.loc[auto_rej, "Risk_Band"] = "REJECT"

    # NPA high-risk flag
    if "NPA_Prob" in df.columns:
        df["NPA_Alert"] = df["NPA_Prob"] >= 0.60

    # Scorecard sheet
    base_cols = [c for c in [
        "company name","Sector","AHP_Score","ML_Score",
        "NPA_Prob","NPA_Score","Hybrid_Score","Model_Used",
        "Grade","Decision","Risk_Band","Risk_Interpretation",
        "TOPSIS","VIKOR","Auto_Reject","NPA_Alert",
    ] if c in df.columns]
    scorecard = (
        df[base_cols].copy()
        .sort_values("Hybrid_Score", ascending=False)
        .reset_index(drop=True)
    )
    scorecard.insert(0, "Rank", range(1, len(scorecard) + 1))

    # Actual vs Predicted
    avp = build_actual_vs_predicted(df, ahp_model, ahp_imputer, ahp_features)
    avp.insert(0, "Sector", sector)

    # Statistics
    stats_rows = []
    if not avp.empty and "Actual_AHP" in avp.columns and "Predicted_ML" in avp.columns:
        s = compute_model_statistics(
            avp["Actual_AHP"].astype(float),
            avp["Predicted_ML"].astype(float),
        )
        stats_rows.append({
            "Sheet":       sheet_name,
            "Sector":      sector,
            "N_Companies": s["n"],
            "R2":          round(s["r2"],  4),
            "MAE":         round(s["mae"], 4),
            "RMSE":        round(s["rmse"],4),
            "MAPE_%":      round(s["mape"],2),
            "Rating":      "EXCELLENT" if s["r2"] > 0.8 else ("GOOD" if s["r2"] > 0.6 else "FAIR"),
        })
    stats_df = pd.DataFrame(stats_rows)

    # Red flags
    rf_rows = []
    for _, row in df.iterrows():
        for f in detect_red_flags(row):
            rf_rows.append({
                "Company":  row.get("company name", "Unknown"),
                "Sector":   sector,
                "Trigger":  f["trigger"],
                "Severity": f["severity"],
                "Message":  f["message"],
                "Column":   f["column"],
                "Value":    f["value"],
            })
        # NPA alert as red flag
        if "NPA_Prob" in row and pd.notna(row["NPA_Prob"]) and row["NPA_Prob"] >= 0.60:
            rf_rows.append({
                "Company":  row.get("company name", "Unknown"),
                "Sector":   sector,
                "Trigger":  "NPA_HIGH_PROBABILITY",
                "Severity": "CRITICAL",
                "Message":  f"NPA default probability {round(row['NPA_Prob']*100,1)}% >= 60%",
                "Column":   "NPA_Prob",
                "Value":    f"{round(row['NPA_Prob']*100,1)}%",
            })
    flags_df = pd.DataFrame(rf_rows)

    # AHP breakdown
    bd_rows = []
    for _, row in df.iterrows():
        bd = ahp_breakdown(row)
        for cat, v in bd.items():
            if cat == "TotalScore": continue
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

    ahp_model, ahp_imputer, ahp_features, \
    npa_model, npa_imputer, npa_features = load_artifacts()

    try:
        sheets = pd.read_excel(inp, sheet_name=None)
    except Exception as e:
        print(f"❌  Cannot read Excel: {e}")
        sys.exit(1)

    out_file = Path(output_path) if output_path else (
        OUTPUT_DIR / f"Scorecard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    )

    all_scores: List[pd.DataFrame] = []
    all_avp:    List[pd.DataFrame] = []
    all_stats:  List[pd.DataFrame] = []
    all_flags:  List[pd.DataFrame] = []
    all_bd:     List[pd.DataFrame] = []

    with pd.ExcelWriter(str(out_file), engine="openpyxl") as writer:
        for sheet_name, raw_df in sheets.items():
            if raw_df is None or raw_df.empty:
                continue

            results = process_sheet(
                sheet_name, raw_df,
                ahp_model, ahp_imputer, ahp_features,
                npa_model,  npa_imputer,  npa_features,
            )
            if not results:
                continue

            _safe_write(writer, results["scorecard"],  f"Score_{sheet_name[:24]}")
            _safe_write(writer, results["comparison"], f"AvP_{sheet_name[:26]}")
            _safe_write(writer, results["red_flags"],  f"Flags_{sheet_name[:24]}")

            for key, lst in [
                ("scorecard",  all_scores),
                ("comparison", all_avp),
                ("statistics", all_stats),
                ("red_flags",  all_flags),
                ("breakdown",  all_bd),
            ]:
                d = results[key].copy()
                if not d.empty:
                    d.insert(0, "Source_Sheet", sheet_name)
                    lst.append(d)

        # Summary sheets
        if all_scores:
            summary = (
                pd.concat(all_scores, ignore_index=True)
                .sort_values("Hybrid_Score", ascending=False)
                .reset_index(drop=True)
            )
            summary.insert(0, "Overall_Rank", range(1, len(summary) + 1))
            _safe_write(writer, summary, "Summary_All")

        if all_avp:
            _safe_write(writer, pd.concat(all_avp,   ignore_index=True), "ActualVsPredicted")
        if all_stats:
            _safe_write(writer, pd.concat(all_stats, ignore_index=True), "Model_Statistics")
        if all_flags:
            rf_all = pd.concat(all_flags, ignore_index=True)
            rf_all = rf_all.sort_values(
                "Severity",
                key=lambda s: s.map({"CRITICAL":4,"HIGH":3,"MEDIUM":2,"LOW":1}).fillna(0),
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
        gd = merged["Grade"].value_counts().to_dict() if "Grade" in merged.columns else {}
        print("\n  Grade Distribution:")
        for g in ["A","B","C","D"]:
            n = gd.get(g, 0)
            if n: print(f"    Grade {g}: {n}")

        if "NPA_Prob" in merged.columns:
            high_npa = int((merged["NPA_Prob"] >= 0.60).sum())
            if high_npa:
                print(f"\n  ⚠️  {high_npa} companies with NPA probability >= 60%")

        if all_flags:
            crit = pd.concat(all_flags, ignore_index=True)
            nc   = int((crit.get("Severity", pd.Series()) == "CRITICAL").sum())
            print(f"\n  Red Flags: {len(crit)} total  |  CRITICAL: {nc}")

        model_used = merged.get("Model_Used", pd.Series()).iloc[0] if len(merged) > 0 else "N/A"
        print(f"\n  Model: {model_used}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MSME Credit Scorecard — Batch Prediction")
    ap.add_argument("--input",  required=True,  help="Input Excel path")
    ap.add_argument("--output", required=False, help="Output Excel path (optional)")
    args = ap.parse_args()
    main(args.input, args.output)