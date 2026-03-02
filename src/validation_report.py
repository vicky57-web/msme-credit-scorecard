# from __future__ import annotations

# import json
# from pathlib import Path
# from typing import Any, Dict, Tuple

# import numpy as np
# import pandas as pd

# from common import metric_weights, submetric_weights


# def calculate_consistency_ratio(pairwise: np.ndarray) -> Tuple[float, bool]:
#     a = np.array(pairwise, dtype=float)
#     if a.ndim != 2 or a.shape[0] != a.shape[1]:
#         raise ValueError("pairwise must be a square matrix")
#     n = a.shape[0]
#     if n < 3:
#         return 0.0, True

#     eigvals = np.linalg.eigvals(a)
#     lambda_max = float(np.max(np.real(eigvals)))
#     ci = (lambda_max - n) / (n - 1)

#     ri_table = {
#         1: 0.0,
#         2: 0.0,
#         3: 0.58,
#         4: 0.90,
#         5: 1.12,
#         6: 1.24,
#         7: 1.32,
#         8: 1.41,
#         9: 1.45,
#         10: 1.49,
#         11: 1.51,
#         12: 1.48,
#         13: 1.56,
#         14: 1.57,
#         15: 1.59,
#     }
#     ri = float(ri_table.get(n, 1.59))
#     if ri == 0.0:
#         return 0.0, True

#     cr = float(ci / ri)
#     return cr, cr < 0.10


# def _pairwise_from_weights(weights: Dict[str, float]) -> Tuple[np.ndarray, list]:
#     keys = [k for k in weights.keys()]
#     w = np.array([float(weights[k]) for k in keys], dtype=float)
#     if np.any(w <= 0) or np.allclose(w.sum(), 0.0):
#         raise ValueError("All weights must be positive and sum must be > 0")
#     n = len(w)
#     m = np.zeros((n, n), dtype=float)
#     for i in range(n):
#         for j in range(n):
#             m[i, j] = w[i] / w[j]
#     return m, keys


# def generate_ahp_validation() -> pd.DataFrame:
#     rows = []

#     m_main, main_keys = _pairwise_from_weights(metric_weights)
#     cr_main, ok_main = calculate_consistency_ratio(m_main)
#     rows.append(
#         {
#             "scope": "MAIN_CRITERIA",
#             "name": "Overall Category Weights",
#             "num_criteria": len(main_keys),
#             "consistency_ratio": cr_main,
#             "is_consistent": ok_main,
#         }
#     )

#     for cat, w_map in (submetric_weights or {}).items():
#         if not isinstance(w_map, dict) or len(w_map) < 2:
#             continue
#         try:
#             m_sub, sub_keys = _pairwise_from_weights({k: float(v) for k, v in w_map.items()})
#             cr_sub, ok_sub = calculate_consistency_ratio(m_sub)
#             rows.append(
#                 {
#                     "scope": "SUB_CRITERIA",
#                     "name": str(cat),
#                     "num_criteria": len(sub_keys),
#                     "consistency_ratio": cr_sub,
#                     "is_consistent": ok_sub,
#                 }
#             )
#         except Exception:
#             rows.append(
#                 {
#                     "scope": "SUB_CRITERIA",
#                     "name": str(cat),
#                     "num_criteria": len(list(w_map.keys())),
#                     "consistency_ratio": float("nan"),
#                     "is_consistent": False,
#                 }
#             )

#     return pd.DataFrame(rows)


# def _normalize_metrics_payload(payload: Any) -> Dict[str, Any]:
#     if isinstance(payload, dict) and {"mae", "rmse", "r2"}.issubset(set(payload.keys())):
#         return {"default": payload}
#     if isinstance(payload, dict):
#         return payload
#     return {}


# def generate_model_validation() -> pd.DataFrame | None:
#     metrics_path = Path("models/model_metrics.json")
#     if not metrics_path.exists():
#         return None

#     try:
#         raw = json.loads(metrics_path.read_text(encoding="utf-8"))
#     except Exception:
#         return None

#     metrics = _normalize_metrics_payload(raw)
#     if not metrics:
#         return None

#     rows = []
#     for key, m in metrics.items():
#         if not isinstance(m, dict):
#             continue

#         r2 = float(m.get("r2", float("nan")))
#         rmse = float(m.get("rmse", float("nan")))
#         mae = float(m.get("mae", float("nan")))
#         cv_mean = float(m.get("cv_r2_mean", m.get("cv_mean", float("nan"))))
#         cv_std = float(m.get("cv_r2_std", m.get("cv_std", float("nan"))))
#         samples = int(m.get("rows", m.get("samples", 0)) or 0)

#         if np.isfinite(r2) and r2 > 0.7:
#             rating = "EXCELLENT"
#         elif np.isfinite(r2) and r2 > 0.5:
#             rating = "GOOD"
#         elif np.isfinite(r2) and r2 > 0.3:
#             rating = "FAIR"
#         else:
#             rating = "POOR"

#         rows.append(
#             {
#                 "segment": str(key),
#                 "r2": r2,
#                 "rmse": rmse,
#                 "mae": mae,
#                 "cv_r2_mean": cv_mean,
#                 "cv_r2_std": cv_std,
#                 "samples": samples,
#                 "rating": rating,
#             }
#         )

#     if not rows:
#         return None
#     return pd.DataFrame(rows)


# def main():
#     print("\n" + "🔥" * 40)
#     print(" CREDIT SCORECARD - STATISTICAL VALIDATION REPORT ")
#     print("🔥" * 40 + "\n")

#     ahp_df = generate_ahp_validation()
#     model_df = generate_model_validation()

#     output_dir = Path("validation_reports")
#     output_dir.mkdir(exist_ok=True)

#     ahp_path = output_dir / "ahp_consistency_report.csv"
#     ahp_df.to_csv(ahp_path, index=False)

#     model_path = None
#     if model_df is not None:
#         model_path = output_dir / "model_performance_report.csv"
#         model_df.to_csv(model_path, index=False)

#     print("=" * 80)
#     print(f"✅ AHP report saved: {ahp_path.resolve()}")
#     if model_path is not None:
#         print(f"✅ Model report saved: {model_path.resolve()}")
#     else:
#         print("⚠️ Model report not generated (models/model_metrics.json missing or invalid)")
#     print("=" * 80)

#     ok_all = True
#     if "is_consistent" in ahp_df.columns and len(ahp_df) > 0:
#         ok_all = bool(ahp_df["is_consistent"].fillna(False).all())

#     print("\n📋 SUMMARY FOR BANK OFFICIALS:")
#     print("-" * 80)
#     if ok_all:
#         print("1. AHP weights are consistent (CR < 0.10) for available criteria sets")
#     else:
#         print("1. AHP consistency check found issues in some criteria sets (CR >= 0.10)")
#     if model_df is not None:
#         best = model_df.sort_values("r2", ascending=False).iloc[0].to_dict()
#         print(f"2. Best segment R²: {best.get('r2', float('nan')):.4f} | Rating: {best.get('rating', 'NA')}")
#         print("3. Cross-validation numbers are included where available")
#     else:
#         print("2. Model performance file not found/invalid (run train.py first to generate model_metrics.json)")
#     print("4. Hybrid approach (60% AHP + 40% ML) can be explained with AHP + model metrics")
#     print("\n✅ READY FOR REVIEW (share reports + UI link)\n")


# if __name__ == "__main__":
#     main()


"""
validation_report.py  ─  MSME Credit Scorecard  |  Statistical Validation
==========================================================================
Run:  python validation_report.py

Senior Requirements Covered:
  C. Actual vs Predicted comparison
  D. Statistical validation (MAE, RMSE, R², AHP Consistency Ratio)

Outputs to validation_reports/:
  ahp_consistency_report.csv    ← AHP CR < 0.10 check
  model_performance_report.csv  ← R², MAE, RMSE, MAPE
  actual_vs_predicted.csv       ← copied from models/ if available
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from common import metric_weights, submetric_weights

# ─── Paths ─────────────────────────────────────────────────────────
_SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR    = _SCRIPT_DIR.parent if _SCRIPT_DIR.name.lower() == "src" else _SCRIPT_DIR
MODELS_DIR  = _SCRIPT_DIR / "models"
OUTPUT_DIR  = _SCRIPT_DIR / "validation_reports"
OUTPUT_DIR.mkdir(exist_ok=True)

# ══════════════════════════════════════════════════════════════════
# AHP CONSISTENCY  (Req D)
# ══════════════════════════════════════════════════════════════════

RI_TABLE: Dict[int, float] = {
    1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12,
    6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49,
    11: 1.51, 12: 1.48, 13: 1.56, 14: 1.57, 15: 1.59,
}


def consistency_ratio(pairwise: np.ndarray) -> Tuple[float, bool]:
    """Compute AHP Consistency Ratio. Consistent if CR < 0.10."""
    a = np.array(pairwise, dtype=float)
    n = a.shape[0]
    if n < 3:
        return 0.0, True
    eigvals    = np.linalg.eigvals(a)
    lambda_max = float(np.max(np.real(eigvals)))
    ci         = (lambda_max - n) / max(n - 1, 1)
    ri         = float(RI_TABLE.get(n, 1.59))
    if ri == 0:
        return 0.0, True
    cr = float(ci / ri)
    return cr, cr < 0.10


def _build_pairwise(weights: Dict[str, float]) -> Tuple[np.ndarray, List[str]]:
    keys = [k for k, v in weights.items() if v > 0]
    w    = np.array([float(weights[k]) for k in keys], dtype=float)
    if np.any(w <= 0):
        raise ValueError("All weights must be positive")
    n = len(w)
    m = np.outer(w, 1.0 / w)
    return m, keys


def generate_ahp_report() -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    # Main category weights
    try:
        m, keys = _build_pairwise(metric_weights)
        cr, ok  = consistency_ratio(m)
        rows.append({
            "Level":            "MAIN",
            "Name":             "Overall Category Weights",
            "N_Criteria":       len(keys),
            "Consistency_Ratio": round(cr, 4),
            "Is_Consistent":    ok,
            "Status":           "✅ OK" if ok else "❌ INCONSISTENT",
        })
    except Exception as e:
        rows.append({"Level": "MAIN", "Name": "Overall", "Error": str(e)})

    # Sub-metric weights per category
    for cat, w_map in (submetric_weights or {}).items():
        if not isinstance(w_map, dict) or len(w_map) < 2:
            continue
        clean = {k: float(v) for k, v in w_map.items() if float(v) > 0}
        if len(clean) < 2:
            continue
        try:
            m, keys = _build_pairwise(clean)
            cr, ok  = consistency_ratio(m)
            rows.append({
                "Level":             "SUB",
                "Name":              str(cat),
                "N_Criteria":        len(keys),
                "Consistency_Ratio": round(cr, 4),
                "Is_Consistent":     ok,
                "Status":            "✅ OK" if ok else "❌ INCONSISTENT",
            })
        except Exception as e:
            rows.append({
                "Level": "SUB", "Name": str(cat),
                "N_Criteria": len(w_map), "Error": str(e),
            })

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════
# MODEL PERFORMANCE REPORT  (Req D)
# ══════════════════════════════════════════════════════════════════

def generate_model_report() -> pd.DataFrame | None:
    mp = MODELS_DIR / "model_metrics.json"
    if not mp.exists():
        return None

    try:
        raw = json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return None

    # Handle both flat dict and nested dict
    if isinstance(raw, dict) and "r2" in raw:
        segments = {"Overall": raw}
    elif isinstance(raw, dict):
        segments = {k: v for k, v in raw.items() if isinstance(v, dict) and "r2" in v}
    else:
        return None

    if not segments:
        # Still show what we have
        r2   = float(raw.get("r2",   float("nan")))
        mae  = float(raw.get("mae",  float("nan")))
        rmse = float(raw.get("rmse", float("nan")))
        mape = float(raw.get("mape", float("nan")))
        cv_m = float(raw.get("cv_mean", float("nan")))
        cv_s = float(raw.get("cv_std",  float("nan")))
        n    = int(raw.get("n_rows", 0))
        rating = "EXCELLENT" if r2 > 0.8 else ("GOOD" if r2 > 0.6 else "FAIR")
        return pd.DataFrame([{
            "Segment": "Overall", "Model": raw.get("model", "NA"),
            "R2": r2, "MAE": mae, "RMSE": rmse, "MAPE_%": mape,
            "CV_Mean": cv_m, "CV_Std": cv_s, "N_Rows": n, "Rating": rating,
        }])

    rows = []
    for seg, m in segments.items():
        r2   = float(m.get("r2",   float("nan")))
        rating = "EXCELLENT" if r2 > 0.8 else ("GOOD" if r2 > 0.6 else "FAIR")
        rows.append({
            "Segment":  str(seg),
            "Model":    raw.get("model", m.get("model", "NA")),
            "R2":       round(r2, 4),
            "MAE":      round(float(m.get("mae",  float("nan"))), 4),
            "RMSE":     round(float(m.get("rmse", float("nan"))), 4),
            "MAPE_%":   round(float(m.get("mape", float("nan"))), 2),
            "CV_Mean":  round(float(raw.get("cv_mean", m.get("cv_mean", float("nan")))), 4),
            "CV_Std":   round(float(raw.get("cv_std",  m.get("cv_std",  float("nan")))), 4),
            "N_Rows":   int(raw.get("n_rows", m.get("n_rows", m.get("n", 0))) or 0),
            "Rating":   rating,
        })

    return pd.DataFrame(rows) if rows else None


# ══════════════════════════════════════════════════════════════════
# SECTOR WEIGHT DOCUMENTATION  (Req B)
# ══════════════════════════════════════════════════════════════════

def generate_sector_weights_doc() -> pd.DataFrame:
    """Document all sector-wise weights for audit trail."""
    from common import SECTOR_CATEGORY_WEIGHTS
    rows = []
    for sector, cat_weights in SECTOR_CATEGORY_WEIGHTS.items():
        for cat, w in cat_weights.items():
            rows.append({"Sector": sector, "Category": cat, "Weight": w})
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════
# ALL METRIC WEIGHTS DOCUMENTATION  (Req A)
# ══════════════════════════════════════════════════════════════════

def generate_metric_weights_doc() -> pd.DataFrame:
    """Full weight table: every parameter, every category, every sector."""
    from common import SECTOR_CATEGORY_WEIGHTS, submetric_weights, column_to_criteria_key
    rows = []
    for cat, sub_w in submetric_weights.items():
        for criteria, w in sub_w.items():
            for sector, cat_weights in SECTOR_CATEGORY_WEIGHTS.items():
                cat_w    = cat_weights.get(cat, 0.0)
                final_w  = round(float(w) * float(cat_w), 5)
                rows.append({
                    "Sector":           sector,
                    "Category":         cat,
                    "Metric":           criteria,
                    "Sub_Weight":       w,
                    "Category_Weight":  cat_w,
                    "Effective_Weight": final_w,
                })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

def main() -> None:
    print("\n" + "=" * 70)
    print("  MSME CREDIT SCORECARD — VALIDATION REPORT")
    print("  Senior Requirements: C (Actual vs Predicted) + D (Statistical)")
    print("=" * 70 + "\n")

    ahp_df    = generate_ahp_report()
    model_df  = generate_model_report()
    sector_df = generate_sector_weights_doc()
    weights_df = generate_metric_weights_doc()

    # Save CSVs
    ahp_path     = OUTPUT_DIR / "ahp_consistency_report.csv"
    model_path   = OUTPUT_DIR / "model_performance_report.csv"
    sector_path  = OUTPUT_DIR / "sector_weight_documentation.csv"
    weights_path = OUTPUT_DIR / "all_metric_weights.csv"
    avp_src      = MODELS_DIR / "actual_vs_predicted.csv"
    avp_dst      = OUTPUT_DIR / "actual_vs_predicted.csv"

    ahp_df.to_csv(ahp_path,     index=False)
    sector_df.to_csv(sector_path,  index=False)
    weights_df.to_csv(weights_path, index=False)

    if model_df is not None:
        model_df.to_csv(model_path, index=False)
    if avp_src.exists():
        import shutil
        shutil.copy(avp_src, avp_dst)

    # Print summary
    print("─" * 70)
    print("1. AHP CONSISTENCY CHECK  (Req D)")
    print("─" * 70)
    if not ahp_df.empty and "Is_Consistent" in ahp_df.columns:
        all_ok = bool(ahp_df["Is_Consistent"].fillna(False).all())
        for _, r in ahp_df.iterrows():
            s = r.get("Status", "")
            print(f"   {r.get('Level',''):<6}  {r.get('Name',''):<40}  CR={r.get('Consistency_Ratio','NA')}  {s}")
        print(f"\n   Overall: {'✅ ALL CONSISTENT' if all_ok else '⚠️ SOME INCONSISTENT (review weights)'}")
    else:
        print("   ⚠️  Could not compute AHP consistency")

    print("\n" + "─" * 70)
    print("2. MODEL PERFORMANCE  (Req D)")
    print("─" * 70)
    if model_df is not None:
        for _, r in model_df.iterrows():
            print(f"   Segment: {r.get('Segment','NA'):<20}  Model: {r.get('Model','NA')}")
            print(f"     R²:    {r.get('R2','NA')}   {'✅' if float(r.get('R2',0) or 0) > 0.8 else '⚠️'}")
            print(f"     MAE:   {r.get('MAE','NA')}")
            print(f"     RMSE:  {r.get('RMSE','NA')}")
            print(f"     MAPE:  {r.get('MAPE_%','NA')}%")
            print(f"     CV R²: {r.get('CV_Mean','NA')} ± {r.get('CV_Std','NA')}")
            print(f"     Rating: {r.get('Rating','NA')}")
    else:
        print("   ⚠️  No model metrics found → Run  python train.py  first")

    print("\n" + "─" * 70)
    print("3. ACTUAL vs PREDICTED  (Req C)")
    print("─" * 70)
    if avp_dst.exists():
        avp = pd.read_csv(avp_dst)
        print(f"   Companies: {len(avp)}")
        if "Abs_Difference" in avp.columns:
            print(f"   Mean Abs Diff: {avp['Abs_Difference'].mean():.4f}")
        if "Actual_Grade" in avp.columns and "Predicted_Grade" in avp.columns:
            match = (avp["Actual_Grade"] == avp["Predicted_Grade"]).mean() * 100
            print(f"   Grade Match Rate: {match:.1f}%")
        print(f"   File: {avp_dst}")
    else:
        print("   ⚠️  actual_vs_predicted.csv not found → Run  python train.py  first")

    print("\n" + "─" * 70)
    print("4. SECTOR BIFURCATION  (Req B)")
    print("─" * 70)
    for sector in sector_df["Sector"].unique():
        cats = sector_df[sector_df["Sector"] == sector][["Category", "Weight"]].values
        wstr = "  |  ".join(f"{c}: {w:.0%}" for c, w in cats)
        print(f"   {sector:<15} {wstr}")

    print("\n" + "─" * 70)
    print("FILES SAVED:")
    for p in [ahp_path, model_path, sector_path, weights_path, avp_dst]:
        if p.exists():
            print(f"  ✅  {p}")
    print("\n✅  VALIDATION COMPLETE\n")


if __name__ == "__main__":
    main()