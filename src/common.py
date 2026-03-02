

# from __future__ import annotations
# import re
# from typing import Dict, Optional, Any
# import numpy as np
# import pandas as pd

# SPECIAL_VALUES = {
#     "not available", "not applicable", "missing", "na", "n/a", "-", "--", "",
#     "nan", "none", "null"
# }

# ALIASES = {
#     "company": "company name",
#     "company_name": "company name",
#     "name": "company name",
#     "entity name": "company name",
#     "borrower name": "company name",
#     "receivables turnover": "receivable turnover",
#     "receivable turnover ratio": "receivable turnover",
#     "interest coverage": "interest coverage ratio",
#     "de ratio": "d/e ratio",
#     "d/e": "d/e ratio",
#     "debt equity": "d/e ratio",
#     "altman z-score": "altman z score",
#     "gst q1": "gst q1",
#     "gst q2": "gst q2",
#     "gst q3": "gst q3",
#     "gst q4": "gst q4",
# }

# def normalize_colname(name: str) -> str:
#     s = "" if name is None else str(name)
#     s = s.strip().lower().replace("_", " ")
#     s = re.sub(r"\s+", " ", s)
#     return ALIASES.get(s, s)

# def to_float(x: Any) -> float:
#     if x is None or (isinstance(x, float) and np.isnan(x)):
#         return np.nan
#     if isinstance(x, (int, float, np.integer, np.floating)):
#         return float(x)
#     s = str(x).strip().replace("−", "-")
#     if s.lower() in SPECIAL_VALUES:
#         return np.nan
#     s = s.replace("%", "").replace(",", "")
#     s = re.sub(r"\byears?\b", "", s, flags=re.IGNORECASE).strip()
#     try:
#         return float(s)
#     except Exception:
#         return np.nan

# def clean_company_name(x: Any):
#     if x is None or (isinstance(x, float) and np.isnan(x)):
#         return np.nan
#     s = str(x).strip()
#     if s == "" or s.lower() in SPECIAL_VALUES:
#         return np.nan
#     return s

# def mode_or_nan(series: pd.Series):
#     s = series.dropna()
#     if s.empty:
#         return np.nan
#     return s.value_counts().index[0]

# metric_weights = {
#     "Financial Metrics": 0.25,
#     "Banking & Creditworthiness": 0.35,
#     "Business Health & Risk Factors": 0.25,
#     "Advanced Risk Metrics": 0.15,
# }

# category_metrics = {
#     "Financial Metrics": [
#         "revenue growth", "ebitda margin", "ebit margin",
#         "receivable turnover", "roe", "roce", "dso", "working capital ratio"
#     ],
#     "Banking & Creditworthiness": [
#         "quick ratio", "current ratio", "d/e ratio",
#         "interest coverage ratio", "dsr"
#     ],
#     "Business Health & Risk Factors": [
#         "business vintage", "altman z score",
#         "customer profile", "industry outlook"
#     ],
#     "Advanced Risk Metrics": [
#         "compliance risk", "gst seasonality",
#         "customer concentration", "supplier concentration"
#     ],
# }

# column_to_criteria_key = {
#     "revenue growth": "Revenue Growth",
#     "ebitda margin": "EBITDA Margin",
#     "ebit margin": "EBIT Margin",
#     "receivable turnover": "Receivables Turnover",
#     "roe": "ROE",
#     "roce": "ROCE",
#     "dso": "DSO",
#     "working capital ratio": "Working Capital Ratio",
#     "quick ratio": "Quick Ratio",
#     "current ratio": "Current Ratio",
#     "d/e ratio": "D/E Ratio",
#     "interest coverage ratio": "Interest Coverage",
#     "dsr": "DSR",
#     "business vintage": "Business Vintage",
#     "altman z score": "Altman Z-Score",
#     "customer profile": "Customer Profile",
#     "industry outlook": "Industry Outlook",
#     "compliance risk": "Compliance Risk",
#     "gst seasonality": "GST Seasonality",
#     "customer concentration": "Customer Concentration",
#     "supplier concentration": "Supplier Concentration",
# }

# submetric_weights = {
#     "Financial Metrics": {
#         "Revenue Growth": 0.06,
#         "EBITDA Margin": 0.05,
#         "EBIT Margin": 0.04,
#         "Receivables Turnover": 0.03,
#         "ROE": 0.04,
#         "ROCE": 0.04,
#         "DSO": 0.03,
#         "Working Capital Ratio": 0.02,
#     },
#     "Banking & Creditworthiness": {
#         "Quick Ratio": 0.10,
#         "Current Ratio": 0.08,
#         "D/E Ratio": 0.08,
#         "Interest Coverage": 0.06,
#         "DSR": 0.08,
#     },
#     "Business Health & Risk Factors": {
#         "Business Vintage": 0.06,
#         "Altman Z-Score": 0.10,
#         "Customer Profile": 0.06,
#         "Industry Outlook": 0.08,
#     },
#     "Advanced Risk Metrics": {
#         "Compliance Risk": 0.05,
#         "GST Seasonality": 0.04,
#         "Customer Concentration": 0.03,
#         "Supplier Concentration": 0.03,
#     },
# }

# categorical_mappings: Dict[str, Dict[str, int]] = {
#     "customer profile": {
#         "Large Clients": 5, "Mid-Sized Clients": 4, "Mixed Clients": 3,
#         "Small Clients": 2, "Unstable Clients": 1
#     },
#     "industry outlook": {
#         "Strong Growth": 5, "Moderate Growth": 4, "Stable": 3,
#         "Declining": 2, "Severe Decline": 1
#     },
#     "compliance risk": {
#         "Clean": 5, "Good": 4, "Average": 3, "Poor": 2, "High Risk": 1
#     },
# }

# def compute_gst_seasonality(row: pd.Series) -> float:
#     gst_cols = [normalize_colname(c) for c in ["gst q1", "gst q2", "gst q3", "gst q4"]]
#     values = []
#     for c in gst_cols:
#         if c in row.index:
#             val = to_float(row.get(c))
#             if not np.isnan(val):
#                 values.append(val)
#     if len(values) < 2:
#         return np.nan
#     mean_val = float(np.mean(values))
#     if mean_val == 0:
#         return np.nan
#     std_val = float(np.std(values, ddof=1))
#     return float(std_val / mean_val)

# def score_gst_seasonality(cv: float) -> float:
#     if np.isnan(cv):
#         return 3.0
#     if cv <= 0.2:
#         return 5.0
#     if cv <= 0.4:
#         return 4.0
#     if cv <= 0.6:
#         return 3.0
#     if cv <= 0.8:
#         return 2.0
#     return 1.0

# def score_concentration(percentage: float) -> float:
#     if np.isnan(percentage):
#         return 3.0
#     if percentage <= 20:
#         return 5.0
#     if percentage <= 40:
#         return 4.0
#     if percentage <= 60:
#         return 3.0
#     if percentage <= 80:
#         return 2.0
#     return 1.0

# def score_metric(*args) -> float:
#     if len(args) == 2:
#         metric, value = args
#     elif len(args) == 3:
#         _, metric, value = args
#     else:
#         raise TypeError("score_metric expects (metric,value) or (category,metric,value)")

#     m = normalize_colname(metric)

#     if value is None or (isinstance(value, float) and np.isnan(value)):
#         return 3.0

#     if m in {"customer profile", "industry outlook", "compliance risk"}:
#         if isinstance(value, str):
#             return float(categorical_mappings[m].get(value.strip(), 3))
#         return 3.0

#     x = to_float(value)
#     if np.isnan(x):
#         return 3.0

#     scoring_rules = {
#         "revenue growth": [(20, 5), (10, 4), (0, 3), (-10, 2)],
#         "ebitda margin": [(20, 5), (12, 4), (6, 3), (0, 2)],
#         "ebit margin": [(18, 5), (12, 4), (8, 3), (4, 2)],
#         "receivable turnover": [(8, 5), (5, 4), (3, 3), (1, 2)],
#         "roe": [(20, 5), (12, 4), (6, 3), (0, 2)],
#         "roce": [(18, 5), (12, 4), (6, 3), (0, 2)],
#         "working capital ratio": [(0.3, 5), (0.2, 4), (0.1, 3), (0.0, 2)],
#         "quick ratio": [(1.5, 5), (1.0, 4), (0.7, 3), (0.4, 2)],
#         "current ratio": [(2.0, 5), (1.5, 4), (1.0, 3), (0.8, 2)],
#         "interest coverage ratio": [(5, 5), (3, 4), (2, 3), (1, 2)],
#         "dsr": [(3, 5), (2, 4), (1.5, 3), (1.0, 2)],
#         "business vintage": [(10, 5), (5, 4), (2, 3), (1, 2)],
#         "altman z score": [(3.0, 5), (2.6, 4), (1.8, 3), (1.2, 2)],
#     }

#     reverse_rules = {
#         "dso": [(30, 5), (45, 4), (60, 3), (90, 2)],
#         "d/e ratio": [(0.5, 5), (1.0, 4), (2.0, 3), (3.0, 2)],
#     }

#     if m in scoring_rules:
#         for threshold, sc in scoring_rules[m]:
#             if x >= threshold:
#                 return float(sc)
#         return 1.0

#     if m in reverse_rules:
#         for threshold, sc in reverse_rules[m]:
#             if x <= threshold:
#                 return float(sc)
#         return 1.0

#     if m == "gst seasonality":
#         return score_gst_seasonality(x)

#     if m in {"customer concentration", "supplier concentration"}:
#         return score_concentration(x)

#     return 3.0

# def compute_ahp_score(row: pd.Series) -> float:
#     gst_cv = compute_gst_seasonality(row)
#     row2 = row.copy()
#     row2["gst seasonality"] = gst_cv

#     total = 0.0
#     total_w = 0.0

#     for cat, cat_w in metric_weights.items():
#         cat_score = 0.0
#         used_w = 0.0

#         for metric in category_metrics.get(cat, []):
#             key = normalize_colname(metric)
#             criteria = column_to_criteria_key.get(key, key)
#             w = float(submetric_weights.get(cat, {}).get(criteria, 0.0))
#             s = float(score_metric(key, row2.get(key, np.nan)))
#             cat_score += s * w
#             used_w += w

#         normalized_cat = (cat_score / used_w) if used_w > 0 else 3.0
#         total += normalized_cat * float(cat_w)
#         total_w += float(cat_w)

#     return float(total / total_w) if total_w > 0 else 3.0

# def safe_sheet_name(name: str, prefix: str = "", max_len: int = 31) -> str:
#     s = re.sub(r"[:\\/?*\[\]]", "_", str(name)).strip()
#     s = f"{prefix}{s}" if prefix else s
#     return s[:max_len]

# def clean_one_sheet_df(raw_df: pd.DataFrame, sheet_name: str) -> Optional[pd.DataFrame]:
#     if raw_df is None or raw_df.empty:
#         return None

#     df = raw_df.copy()
#     df.columns = [normalize_colname(c) for c in df.columns]

#     if "company name" not in df.columns:
#         for cand in ["company", "name", "entity name", "borrower name"]:
#             if cand in df.columns:
#                 df["company name"] = df[cand]
#                 break

#     if "company name" not in df.columns:
#         df["company name"] = "Unknown"

#     df["company name"] = df["company name"].apply(clean_company_name)
#     df = df.dropna(subset=["company name"]).copy()
#     if df.empty:
#         return None

#     needed = set(sum(category_metrics.values(), [])) | {"company name"} | {"gst q1", "gst q2", "gst q3", "gst q4"}
#     for c in needed:
#         if c not in df.columns:
#             df[c] = np.nan

#     for c in df.columns:
#         if c == "company name":
#             continue
#         if c in {"customer profile", "industry outlook", "compliance risk"}:
#             df[c] = df[c].astype(str).str.strip()
#             df.loc[df[c].str.lower().isin(SPECIAL_VALUES), c] = np.nan
#         else:
#             df[c] = df[c].map(to_float)

#     num_cols = [c for c in df.columns if c not in {"company name", "customer profile", "industry outlook", "compliance risk"}]
#     agg = {c: "mean" for c in num_cols}
#     for cat_col in ["customer profile", "industry outlook", "compliance risk"]:
#         if cat_col in df.columns:
#             agg[cat_col] = mode_or_nan

#     out = df.groupby("company name", dropna=False, as_index=False).agg(agg)
#     out["source_sheet"] = sheet_name
#     return out

# def build_scorecard(pred_df: pd.DataFrame) -> pd.DataFrame:
#     df = pred_df.copy()
#     df["Predicted Score"] = pd.to_numeric(df["Predicted Score"], errors="coerce")

#     def grade_code(score):
#         if pd.isna(score): return "NA"
#         if score >= 4.0: return "A"
#         if score >= 3.3: return "B"
#         if score >= 2.5: return "C"
#         return "D"

#     grade_label = {"A": "A (Low Risk)", "B": "B (Moderate)", "C": "C (High Risk)", "D": "D (Reject)", "NA": "NA"}
#     decision_map = {"A": "APPROVE", "B": "APPROVE", "C": "REVIEW", "D": "REJECT", "NA": "REVIEW"}
#     band_map = {"A": "LOW RISK", "B": "MODERATE RISK", "C": "HIGH RISK", "D": "REJECT", "NA": "REVIEW"}

#     df["Grade_Code"] = df["Predicted Score"].apply(grade_code)
#     df["Grade"] = df["Grade_Code"].map(grade_label)
#     df["Decision"] = df["Grade_Code"].map(decision_map)
#     df["Risk Band"] = df["Grade_Code"].map(band_map)

#     df = df.sort_values("Predicted Score", ascending=False).reset_index(drop=True)
#     df.insert(0, "Rank", range(1, len(df) + 1))
#     return df.drop(columns=["Grade_Code"])


"""
common.py  ─  MSME Credit Scorecard  |  Core Library
=====================================================
Fully aligned with MSME_Credit_Risk_Dataset_COMPLETE.xlsx column names & values.

Dataset columns used:
  Company Name, Sector Tag, Revenue Growth (%), EBITDA Margin (%), ROE (%), ROCE (%),
  Receivable Turnover (RT), DSO (Days), D/E Ratio, Quick Ratio, Current Ratio,
  Interest Coverage Ratio, DSR (Debt Service Ratio), Business Vintage (Years),
  Customer Profile, Industry Outlook, Legal Compliance Status, Altman Z Score,
  Quarterly Sales Variance (%), Customer Concentration, Supplier Concentration,
  Previous Defaults Count, Credit Bureau Score (CIBIL Proxy), Collateral Coverage (%)

Senior Requirements:
  A. Multi-parameter + weighted score
  B. Industry bifurcation (Manufacturing / Services / Trading / Healthcare / IT)
  C. Actual vs Predicted comparison
  D. Statistical validation (MAE, RMSE, R²)
  E. High-Risk / Bankruptcy trigger flags
  F. ML-based + AHP hybrid scoring
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ══════════════════════════════════════════════════════════════════
# 1.  SPECIAL VALUES
# ══════════════════════════════════════════════════════════════════

SPECIAL_VALUES = {
    "not available", "not applicable", "missing", "na", "n/a",
    "-", "--", "", "nan", "none", "null",
}

# ══════════════════════════════════════════════════════════════════
# 2.  COLUMN ALIASES
#     Maps every possible column name variation → normalized key
#     Dataset exact names are mapped here
# ══════════════════════════════════════════════════════════════════

ALIASES: Dict[str, str] = {
    # Company identifier
    "company":                          "company name",
    "company_name":                     "company name",
    "entity name":                      "company name",
    "borrower name":                    "company name",

    # Financial Metrics — dataset exact names
    "revenue growth (%)":               "revenue growth",
    "revenue growth(%)":                "revenue growth",
    "revenuegrowth":                    "revenue growth",

    "ebitda margin (%)":                "ebitda margin",
    "ebitda margin(%)":                 "ebitda margin",
    "ebitdamargin":                     "ebitda margin",

    "roe (%)":                          "roe",
    "return on equity":                 "roe",

    "roce (%)":                         "roce",
    "return on capital employed":       "roce",

    "receivable turnover (rt)":         "receivable turnover",
    "receivables turnover":             "receivable turnover",
    "receivable turnover ratio":        "receivable turnover",
    "receivableturnover":               "receivable turnover",

    "dso (days)":                       "dso",
    "days sales outstanding":           "dso",

    # Banking & Creditworthiness
    "d/e ratio":                        "d/e ratio",
    "de ratio":                         "d/e ratio",
    "debt equity":                      "d/e ratio",
    "debt/equity":                      "d/e ratio",

    "interest coverage ratio":          "interest coverage ratio",
    "interest coverage":                "interest coverage ratio",
    "icr":                              "interest coverage ratio",

    "dsr (debt service ratio)":         "dsr",
    "debt service ratio":               "dsr",

    # Business Health
    "business vintage (years)":         "business vintage",
    "business vintage(years)":          "business vintage",

    "altman z score":                   "altman z score",
    "altman z-score":                   "altman z score",
    "altman zscore":                    "altman z score",
    "altman z":                         "altman z score",

    # Compliance — dataset uses "Legal Compliance Status"
    "legal compliance status":          "compliance risk",
    "compliance status":                "compliance risk",
    "compliance_risk":                  "compliance risk",

    # Concentration — dataset uses text categories
    "customer concentration":           "customer concentration",
    "supplier concentration":           "supplier concentration",

    # GST
    "quarterly sales variance (%)":     "gst seasonality",
    "quarterly sales variance(%)":      "gst seasonality",
    "gst sales variance":               "gst seasonality",

    # Sector
    "sector tag":                       "sector",
    "sector_tag":                       "sector",
    "industry":                         "sector",

    # Credit Bureau
    "credit bureau score (cibil proxy)": "credit bureau score",
    "cibil score":                      "credit bureau score",
    "credit score":                     "credit bureau score",

    # Others
    "collateral coverage (%)":          "collateral coverage",
    "previous defaults count":          "previous defaults",
    "piotroski f-score (0-9)":         "piotroski f score",
    "piotroski f score (0-9)":         "piotroski f score",
    "avg monthly eod balance (lakhs)":  "avg monthly balance",
    "loan amount (lakhs)":              "loan amount",
    "credit summation to turnover ratio": "credit turnover ratio",
    "probability of default":           "probability of default",
    "default flag (0=no, 1=yes)":       "default flag",
    "ahp weighted score":               "ahp weighted score",
    "financial metrics score (1-5)":    "financial metrics score",
    "banking & creditworthiness score (1-5)": "banking score",
    "business health score (1-5)":      "business health score",
    "npa risk flag":                    "npa risk flag",
    "risk category":                    "risk category",
    "financial year":                   "financial year",
    "region":                           "region",
    "esg risk level":                   "esg risk level",
    "gst filing regularity":            "gst filing regularity",
    "gst sales pattern":                "gst sales pattern",
    "previous tax issues":              "previous tax issues",
}

# ══════════════════════════════════════════════════════════════════
# 3.  SECTOR STATE  (Req B — Industry bifurcation)
# ══════════════════════════════════════════════════════════════════

_CURRENT_SECTOR: str = "general"

# Dataset Sector Tag → internal sector key
SECTOR_TAG_MAP: Dict[str, str] = {
    "manufacturing":        "manufacturing",
    "textile":              "manufacturing",     # textile = manufacturing variant
    "food processing":      "manufacturing",     # food processing = manufacturing
    "it & consulting":      "it",
    "it":                   "it",
    "software":             "it",
    "technology":           "it",
    "healthcare":           "healthcare",
    "medical":              "healthcare",
    "pharma":               "healthcare",
    "services":             "services",
    "legal & professional": "services",          # professional = services
    "consulting":           "services",
    "logistics":            "services",
    "retail":               "trading",           # retail = trading
    "wholesale":            "trading",
    "trading":              "trading",
    "general":              "general",
}


def set_sector(sector: str) -> None:
    """Set current sector — accepts both dataset Sector Tag and internal key."""
    global _CURRENT_SECTOR
    raw = (sector or "general").lower().strip()
    _CURRENT_SECTOR = SECTOR_TAG_MAP.get(raw, raw)


def get_sector() -> str:
    return _CURRENT_SECTOR


# ══════════════════════════════════════════════════════════════════
# 4.  SECTOR-WISE CATEGORY WEIGHTS  (Req A + B)
# ══════════════════════════════════════════════════════════════════

SECTOR_CATEGORY_WEIGHTS: Dict[str, Dict[str, float]] = {
    "manufacturing": {
        "Financial Metrics":              0.40,
        "Banking & Creditworthiness":     0.35,
        "Business Health & Risk Factors": 0.25,
    },
    "services": {
        "Financial Metrics":              0.35,
        "Banking & Creditworthiness":     0.35,
        "Business Health & Risk Factors": 0.30,
    },
    "trading": {
        "Financial Metrics":              0.30,
        "Banking & Creditworthiness":     0.45,
        "Business Health & Risk Factors": 0.25,
    },
    "healthcare": {
        "Financial Metrics":              0.35,
        "Banking & Creditworthiness":     0.30,
        "Business Health & Risk Factors": 0.35,
    },
    "it": {
        "Financial Metrics":              0.30,
        "Banking & Creditworthiness":     0.25,
        "Business Health & Risk Factors": 0.45,
    },
    "general": {
        "Financial Metrics":              0.35,
        "Banking & Creditworthiness":     0.35,
        "Business Health & Risk Factors": 0.30,
    },
}

# Alias for validation_report.py
metric_weights: Dict[str, float] = SECTOR_CATEGORY_WEIGHTS["general"]

# ══════════════════════════════════════════════════════════════════
# 5.  SUB-METRIC WEIGHTS  (Req A — every param has defined weight)
# ══════════════════════════════════════════════════════════════════

submetric_weights: Dict[str, Dict[str, float]] = {
    "Financial Metrics": {
        "Revenue Growth":       0.22,
        "EBITDA Margin":        0.22,
        "ROE":                  0.18,
        "ROCE":                 0.18,
        "Receivables Turnover": 0.10,
        "DSO":                  0.10,
    },
    "Banking & Creditworthiness": {
        "Quick Ratio":          0.20,
        "Current Ratio":        0.18,
        "D/E Ratio":            0.22,
        "Interest Coverage":    0.22,
        "DSR":                  0.18,
    },
    "Business Health & Risk Factors": {
        "Business Vintage":       0.18,
        "Altman Z-Score":         0.22,
        "Customer Profile":       0.12,
        "Industry Outlook":       0.12,
        "Compliance Risk":        0.12,
        "GST Seasonality":        0.12,
        "Customer Concentration": 0.06,
        "Supplier Concentration": 0.06,
    },
}

# ══════════════════════════════════════════════════════════════════
# 6.  CATEGORY → METRIC MAPPING
#     Uses normalized column names (post-ALIASES lookup)
# ══════════════════════════════════════════════════════════════════

category_metrics: Dict[str, List[str]] = {
    "Financial Metrics": [
        "revenue growth",
        "ebitda margin",
        "roe",
        "roce",
        "receivable turnover",
        "dso",
    ],
    "Banking & Creditworthiness": [
        "quick ratio",
        "current ratio",
        "d/e ratio",
        "interest coverage ratio",
        "dsr",
    ],
    "Business Health & Risk Factors": [
        "business vintage",
        "altman z score",
        "customer profile",
        "industry outlook",
        "compliance risk",
        "gst seasonality",
        "customer concentration",
        "supplier concentration",
    ],
}

CATEGORY_METRICS = category_metrics  # alias for predict.py

column_to_criteria_key: Dict[str, str] = {
    "revenue growth":          "Revenue Growth",
    "ebitda margin":           "EBITDA Margin",
    "roe":                     "ROE",
    "roce":                    "ROCE",
    "receivable turnover":     "Receivables Turnover",
    "dso":                     "DSO",
    "quick ratio":             "Quick Ratio",
    "current ratio":           "Current Ratio",
    "d/e ratio":               "D/E Ratio",
    "interest coverage ratio": "Interest Coverage",
    "dsr":                     "DSR",
    "business vintage":        "Business Vintage",
    "altman z score":          "Altman Z-Score",
    "customer profile":        "Customer Profile",
    "industry outlook":        "Industry Outlook",
    "compliance risk":         "Compliance Risk",
    "gst seasonality":         "GST Seasonality",
    "customer concentration":  "Customer Concentration",
    "supplier concentration":  "Supplier Concentration",
}

# ══════════════════════════════════════════════════════════════════
# 7.  CATEGORICAL MAPPINGS
#     ALIGNED WITH ACTUAL DATASET VALUES
# ══════════════════════════════════════════════════════════════════

categorical_mappings: Dict[str, Dict[str, int]] = {
    # Dataset: 'Corporate (B2B)', 'Institutional', 'Retail (B2C)', 'Government', 'Mixed'
    "customer profile": {
        # Dataset values
        "Corporate (B2B)":   5,
        "Institutional":     4,
        "Government":        4,
        "Mixed":             3,
        "Retail (B2C)":      2,
        # Legacy values (from streamlit manual input)
        "Large Clients":     5,
        "Mid-Sized Clients": 4,
        "Mixed Clients":     3,
        "Small Clients":     2,
        "Unstable Clients":  1,
    },
    # Dataset: 'Positive', 'Stable', 'Negative'
    "industry outlook": {
        # Dataset values
        "Positive":          5,
        "Stable":            3,
        "Negative":          1,
        # Legacy values
        "Strong Growth":     5,
        "Moderate Growth":   4,
        "Declining":         2,
        "Severe Decline":    1,
    },
    # Dataset: 'Compliant', 'Minor Issues', 'Major Issues'
    "compliance risk": {
        # Dataset values (Legal Compliance Status → compliance risk)
        "Compliant":         5,
        "Minor Issues":      3,
        "Major Issues":      1,
        # Legacy values
        "Clean":             5,
        "Good":              4,
        "Average":           3,
        "Poor":              2,
        "High Risk":         1,
    },
    # Dataset: 'Low (<20%)', 'Moderate (20-50%)', 'High (>50%)'
    "customer concentration": {
        "Low (<20%)":        5,
        "Moderate (20-50%)": 3,
        "High (>50%)":       1,
    },
    # Dataset: 'Low (<20%)', 'Moderate (20-50%)', 'High (>50%)'
    "supplier concentration": {
        "Low (<20%)":        5,
        "Moderate (20-50%)": 3,
        "High (>50%)":       1,
    },
    # Dataset: 'Consistent Growth', 'Stable', 'Seasonal Fluctuation', 'Irregular', 'Declining'
    "gst sales pattern": {
        "Consistent Growth":     5,
        "Stable":                4,
        "Seasonal Fluctuation":  3,
        "Irregular":             2,
        "Declining":             1,
    },
    # Dataset: 'Regular', 'Irregular', 'Defaulted'
    "gst filing regularity": {
        "Regular":   5,
        "Irregular": 2,
        "Defaulted": 1,
    },
}

# ══════════════════════════════════════════════════════════════════
# 8.  SCORING THRESHOLDS  (Authoritative — from SERVICES.ipynb)
#     DSR thresholds adjusted for dataset range (max=1.8)
# ══════════════════════════════════════════════════════════════════

INF = float("inf")
NINF = float("-inf")

scoring_criteria: Dict[str, Dict[str, Any]] = {
    "Financial Metrics": {
        "Revenue Growth":       [(14, INF, 5), (10, 14, 4), (6, 10, 3), (3, 6, 2), (NINF, 3, 1)],
        "EBITDA Margin":        [(18, INF, 5), (12, 18, 4), (8, 12, 3), (5, 8, 2), (NINF, 5, 1)],
        "ROE":                  [(15, INF, 5), (10, 15, 4), (6, 10, 3), (3, 6, 2), (NINF, 3, 1)],
        "ROCE":                 [(12, INF, 5), (8, 12, 4), (6, 8, 3), (3, 6, 2), (NINF, 3, 1)],
        "Receivables Turnover": [(8, INF, 5), (6, 8, 4), (4, 6, 3), (2, 4, 2), (NINF, 2, 1)],
        # DSO: lower = better (faster collection)
        "DSO":                  [(NINF, 30, 5), (30, 45, 4), (45, 60, 3), (60, 90, 2), (90, INF, 1)],
    },
    "Banking & Creditworthiness": {
        "Quick Ratio":          [(2.0, INF, 5), (1.5, 2.0, 4), (1.2, 1.5, 3), (1.0, 1.2, 2), (NINF, 1.0, 1)],
        "Current Ratio":        [(2.5, INF, 5), (2.0, 2.5, 4), (1.5, 2.0, 3), (1.0, 1.5, 2), (NINF, 1.0, 1)],
        # D/E: lower = better
        "D/E Ratio":            [(NINF, 1.0, 5), (1.0, 2.0, 4), (2.0, 3.0, 3), (3.0, 4.0, 2), (4.0, INF, 1)],
        "Interest Coverage":    [(4.0, INF, 5), (2.5, 4.0, 4), (1.5, 2.5, 3), (1.0, 1.5, 2), (NINF, 1.0, 1)],
        # DSR adjusted: dataset max=1.8, so thresholds scaled down
        "DSR":                  [(1.5, INF, 5), (1.2, 1.5, 4), (0.9, 1.2, 3), (0.6, 0.9, 2), (NINF, 0.6, 1)],
    },
    "Business Health & Risk Factors": {
        "Business Vintage":     [(10, INF, 5), (7, 10, 4), (4, 7, 3), (2, 4, 2), (NINF, 2, 1)],
        "Altman Z-Score":       [(3.0, INF, 5), (2.5, 3.0, 4), (1.8, 2.5, 3), (1.0, 1.8, 2), (NINF, 1.0, 1)],
        # Categorical — handled via categorical_mappings
        "Customer Profile":     None,
        "Industry Outlook":     None,
        "Compliance Risk":      None,
        "GST Seasonality":      None,   # Quarterly Sales Variance (%) — lower = more stable
        "Customer Concentration": None,
        "Supplier Concentration": None,
    },
}

# ══════════════════════════════════════════════════════════════════
# 9.  HIGH-RISK / BANKRUPTCY TRIGGERS  (Req E)
#     Thresholds calibrated for this dataset's actual ranges
# ══════════════════════════════════════════════════════════════════

BANKRUPTCY_TRIGGERS: Dict[str, Dict[str, Any]] = {
    "altman_distress": {
        "column": "altman z score", "condition": "lt", "threshold": 1.8,
        "severity": "CRITICAL",
        "message": "Altman Z < 1.8 → Distress zone. High bankruptcy probability.",
    },
    "negative_ebitda": {
        "column": "ebitda margin", "condition": "lt", "threshold": 0.0,
        "severity": "HIGH",
        "message": "Negative EBITDA → Operating losses. Business not self-sustaining.",
    },
    "very_high_de": {
        "column": "d/e ratio", "condition": "gt", "threshold": 4.0,
        "severity": "CRITICAL",
        "message": "D/E Ratio > 4 → Extremely over-leveraged.",
    },
    "icr_below_one": {
        "column": "interest coverage ratio", "condition": "lt", "threshold": 1.0,
        "severity": "CRITICAL",
        "message": "Interest Coverage < 1.0 → Cannot cover interest from earnings.",
    },
    "poor_liquidity": {
        "column": "quick ratio", "condition": "lt", "threshold": 0.5,
        "severity": "HIGH",
        "message": "Quick Ratio < 0.5 → Severe liquidity crunch.",
    },
    "negative_roe": {
        "column": "roe", "condition": "lt", "threshold": -10.0,
        "severity": "MEDIUM",
        "message": "ROE < -10% → Destroying shareholder value.",
    },
    "major_compliance": {
        "column": "compliance risk", "condition": "eq", "threshold": "Major Issues",
        "severity": "HIGH",
        "message": "Legal Compliance = Major Issues → Serious regulatory risk.",
    },
    "low_dsr": {
        "column": "dsr", "condition": "lt", "threshold": 0.6,
        "severity": "HIGH",
        "message": "DSR < 0.6 → Cannot adequately service debt.",
    },
    "high_customer_concentration": {
        "column": "customer concentration", "condition": "eq", "threshold": "High (>50%)",
        "severity": "MEDIUM",
        "message": "Customer Concentration > 50% → Over-dependence on few customers.",
    },
    "negative_altman": {
        "column": "altman z score", "condition": "lt", "threshold": 1.0,
        "severity": "CRITICAL",
        "message": "Altman Z < 1.0 → Deep distress zone. Immediate review required.",
    },
    "previous_defaults": {
        "column": "previous defaults", "condition": "gt", "threshold": 1,
        "severity": "HIGH",
        "message": "Previous Defaults > 1 → History of credit default.",
    },
}

SEVERITY_ORDER = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}


def detect_red_flags(row: pd.Series) -> List[Dict[str, str]]:
    """Return list of triggered red-flag dicts, sorted by severity."""
    flags = []
    for name, cfg in BANKRUPTCY_TRIGGERS.items():
        col   = cfg["column"]
        cond  = cfg["condition"]
        thr   = cfg["threshold"]
        val   = row.get(col)

        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue

        triggered = False
        if cond == "lt":
            try:    triggered = float(val) < float(thr)
            except Exception: pass
        elif cond == "gt":
            try:    triggered = float(val) > float(thr)
            except Exception: pass
        elif cond == "eq":
            triggered = str(val).strip() == str(thr)

        if triggered:
            flags.append({
                "trigger":  name,
                "severity": cfg["severity"],
                "message":  cfg["message"],
                "column":   col,
                "value":    str(val),
            })

    flags.sort(key=lambda f: SEVERITY_ORDER.get(f["severity"], 0), reverse=True)
    return flags


def is_auto_reject(row: pd.Series) -> Tuple[bool, str]:
    """Auto-reject: ANY CRITICAL or 2+ HIGH triggers."""
    flags    = detect_red_flags(row)
    critical = [f for f in flags if f["severity"] == "CRITICAL"]
    high     = [f for f in flags if f["severity"] == "HIGH"]

    if critical:
        return True, "AUTO-REJECT (CRITICAL): " + "; ".join(f["message"] for f in critical)
    if len(high) >= 2:
        return True, "AUTO-REJECT (2+ HIGH): " + "; ".join(f["message"] for f in high[:2])
    return False, ""


# ══════════════════════════════════════════════════════════════════
# 10. UTILITY FUNCTIONS
# ══════════════════════════════════════════════════════════════════

def normalize_colname(name: Any) -> str:
    """Normalize column name: lowercase, strip, collapse spaces, apply alias."""
    s = "" if name is None else str(name)
    s = s.strip().lower()
    # Remove trailing (%) or (years) patterns but keep for alias lookup first
    s = re.sub(r"\s+", " ", s)
    # Check alias with original cleaned form
    if s in ALIASES:
        return ALIASES[s]
    # Also try without units like (%), (days), (years), (rt)
    s2 = re.sub(r"\s*\([^)]*\)", "", s).strip()
    if s2 in ALIASES:
        return ALIASES[s2]
    return s2 if s2 else s


def parse_numeric_cell(x: Any) -> float:
    """Robust parse: '9 Years', '1,234.56', 'Missing', '-5.5' → float."""
    if x is None:
        return float("nan")
    if isinstance(x, (int, float, np.integer, np.floating)):
        v = float(x)
        return float("nan") if np.isnan(v) else v
    s = str(x).strip().replace("−", "-").replace("–", "-")
    if s.lower() in SPECIAL_VALUES:
        return float("nan")
    s = s.replace("%", "").replace(",", "")
    s = re.sub(r"\byears?\b", "", s, flags=re.IGNORECASE).strip()
    if " or " in s.lower():
        s = s.split(" or ")[0].strip()
    try:
        return float(s)
    except Exception:
        return float("nan")


to_float = parse_numeric_cell  # alias


def clean_company_name(x: Any) -> Any:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return float("nan")
    s = re.sub(r"\s+", " ", str(x).strip())
    if s == "" or s.lower() in SPECIAL_VALUES or s.lower() == "nan":
        return float("nan")
    return s


def mode_or_nan(series: pd.Series) -> Any:
    s = series.dropna()
    return float("nan") if s.empty else s.value_counts().index[0]


def clean_extreme_outliers(df: pd.DataFrame, columns: list, threshold: float = 10) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col not in out.columns or not pd.api.types.is_numeric_dtype(out[col]):
            continue
        q1, q3 = out[col].quantile(0.25), out[col].quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            continue
        out.loc[(out[col] < q1 - threshold * iqr) | (out[col] > q3 + threshold * iqr), col] = float("nan")
    return out


def safe_sheet_name(name: str, prefix: str = "", max_len: int = 31) -> str:
    s = re.sub(r"[:\\/?*\[\]]", "_", str(name)).strip()
    s = f"{prefix}{s}" if prefix else s
    return s[:max_len]


# ══════════════════════════════════════════════════════════════════
# 11. SCORING ENGINE  (Req A)
# ══════════════════════════════════════════════════════════════════

def _score_gst_variance(variance_pct: float) -> float:
    """
    Quarterly Sales Variance (%) → score.
    Dataset column: 'Quarterly Sales Variance (%)'
    Lower variance = more stable = higher score.
    """
    if np.isnan(variance_pct):
        return 3.0
    v = abs(variance_pct)
    if v <= 10:   return 5.0
    if v <= 20:   return 4.0
    if v <= 35:   return 3.0
    if v <= 55:   return 2.0
    return 1.0


def _score_cat_concentration(val: Any) -> float:
    """Score text concentration: 'Low (<20%)'=5, 'Moderate'=3, 'High (>50%)'=1"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 3.0
    s = str(val).strip()
    mapping = categorical_mappings.get("customer concentration", {})
    return float(mapping.get(s, 3))


def score_metric(*args) -> float:
    """
    score_metric(metric, value)            ← streamlit_app.py
    score_metric(category, metric, value)  ← notebooks
    Returns float 1–5.
    """
    if len(args) == 2:
        metric, value = args
    elif len(args) == 3:
        _, metric, value = args
    else:
        raise TypeError("score_metric: pass (metric, value) or (category, metric, value)")

    m = normalize_colname(metric)

    # Missing value → neutral
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 3.0

    # ── Categorical metrics ──────────────────────────────────────
    # Check all categorical mapping keys
    for cat_key, mapping in categorical_mappings.items():
        norm_cat_key = normalize_colname(cat_key)
        if m == norm_cat_key or m == cat_key:
            if isinstance(value, str):
                return float(mapping.get(value.strip(), 3))
            try:
                return float(max(1, min(5, round(float(value)))))
            except Exception:
                return 3.0

    # GST Seasonality = Quarterly Sales Variance
    if m in {"gst seasonality", "quarterly sales variance", "gst sales variance"}:
        x = parse_numeric_cell(value)
        return _score_gst_variance(x)

    # ── Numeric metrics ──────────────────────────────────────────
    x = parse_numeric_cell(value)
    if np.isnan(x):
        return 3.0

    criteria_key = column_to_criteria_key.get(m, m)

    for cat_dict in scoring_criteria.values():
        if criteria_key not in cat_dict:
            continue
        rules = cat_dict[criteria_key]
        if rules is None:
            return 3.0
        if isinstance(rules, list):
            for lower, upper, sc in rules:
                if lower <= x < upper:
                    return float(sc)
            # Out of all ranges → lowest
            return 1.0

    return 3.0


def compute_gst_seasonality(row: pd.Series) -> float:
    """
    Return Quarterly Sales Variance (%) directly from dataset,
    or compute CV from GST Q1-Q4 if available.
    """
    # Direct from dataset column (already normalized)
    for key in ["gst seasonality", "quarterly sales variance"]:
        val = row.get(key)
        if val is not None and not (isinstance(val, float) and np.isnan(val)):
            x = parse_numeric_cell(val)
            if not np.isnan(x):
                return x

    # Fallback: compute from Q1-Q4
    vals = []
    for col in ["gst q1", "gst q2", "gst q3", "gst q4"]:
        v = parse_numeric_cell(row.get(col))
        if not np.isnan(v):
            vals.append(v)
    if len(vals) < 2:
        return float("nan")
    mean_v = float(np.mean(vals))
    if mean_v == 0:
        return float("nan")
    return float(np.std(vals, ddof=1) / mean_v * 100)


def _active_cat_weights() -> Dict[str, float]:
    return SECTOR_CATEGORY_WEIGHTS.get(_CURRENT_SECTOR.lower(), SECTOR_CATEGORY_WEIGHTS["general"])


def compute_ahp_score(row: pd.Series) -> float:
    """Sector-aware weighted AHP score 1–5. (Req A + B + F)"""
    cat_weights = _active_cat_weights()
    total = 0.0
    total_w = 0.0

    for cat, cat_w in cat_weights.items():
        cat_score = 0.0
        used_w    = 0.0

        for metric in category_metrics.get(cat, []):
            key      = normalize_colname(metric)
            criteria = column_to_criteria_key.get(key, key)
            w        = float(submetric_weights.get(cat, {}).get(criteria, 0.0))
            if w == 0:
                continue
            raw_val = row.get(key, float("nan"))
            s       = float(score_metric(key, raw_val))
            cat_score += s * w
            used_w    += w

        normalized = (cat_score / used_w) if used_w > 0 else 3.0
        total      += normalized * float(cat_w)
        total_w    += float(cat_w)

    return float(total / total_w) if total_w > 0 else 3.0


# ══════════════════════════════════════════════════════════════════
# 12. GRADE / RISK DECISION  (Req F)
# ══════════════════════════════════════════════════════════════════

def grade_from_score(score: float) -> Tuple[str, str, str]:
    if pd.isna(score):
        return "NA", "REVIEW", "REVIEW"
    if score >= 4.0:
        return "A", "APPROVE",  "LOW RISK"
    if score >= 3.3:
        return "B", "APPROVE",  "MODERATE RISK"
    if score >= 2.5:
        return "C", "REVIEW",   "HIGH RISK"
    return "D", "REJECT", "VERY HIGH RISK"


def get_risk_interpretation(score: float) -> str:
    if pd.isna(score):
        return "Insufficient data."
    if score >= 4.0:
        return "Strong creditworthiness. Excellent financials, low leverage. Recommend approval."
    if score >= 3.3:
        return "Good creditworthiness. Minor weaknesses. Standard monitoring post-disbursal."
    if score >= 2.5:
        return "Moderate risk. Financial/operational concerns. Additional due diligence needed."
    if score >= 1.5:
        return "High risk. Significant financial stress. Reject or require substantial collateral."
    return "Very high risk / distress zone. Multiple red flags. Recommend rejection."


# ══════════════════════════════════════════════════════════════════
# 13. AHP BREAKDOWN  (predict.py + streamlit_app.py)
# ══════════════════════════════════════════════════════════════════

def ahp_breakdown(row: pd.Series) -> Dict[str, Any]:
    cat_weights = _active_cat_weights()
    result: Dict[str, Any] = {}
    total = 0.0
    total_w = 0.0

    for cat, cat_w in cat_weights.items():
        cat_score = 0.0
        used_w    = 0.0
        metric_rows: List[Dict[str, Any]] = []

        for metric in category_metrics.get(cat, []):
            key      = normalize_colname(metric)
            criteria = column_to_criteria_key.get(key, key)
            w        = float(submetric_weights.get(cat, {}).get(criteria, 0.0))
            if w == 0:
                continue
            raw_val = row.get(key, float("nan"))
            s       = float(score_metric(key, raw_val))
            cat_score += s * w
            used_w    += w
            metric_rows.append({"Metric": criteria, "Value": raw_val, "Score(1-5)": s, "Weight": w})

        normalized   = (cat_score / used_w) if used_w > 0 else 3.0
        contribution = normalized * float(cat_w)
        total       += contribution
        total_w     += float(cat_w)

        result[cat] = {
            "CategoryScore":        float(normalized),
            "CategoryWeight":       float(cat_w),
            "Contribution":         float(contribution),
            "WeightedContribution": float(contribution),
            "Metrics":              metric_rows,
        }

    result["TotalScore"] = float(total / total_w) if total_w > 0 else 3.0
    return result


# ══════════════════════════════════════════════════════════════════
# 14. ACTUAL vs PREDICTED  (Req C)
# ══════════════════════════════════════════════════════════════════

def build_actual_vs_predicted(
    df: pd.DataFrame,
    model,
    imputer,
    feature_cols: List[str],
) -> pd.DataFrame:
    rows_out = []
    for _, row in df.iterrows():
        company = row.get("company name", "Unknown")
        actual  = float(compute_ahp_score(row))

        try:
            row_df = pd.DataFrame([row])
            for f in feature_cols:
                if f not in row_df.columns:
                    row_df[f] = np.nan
            X     = row_df[feature_cols].apply(pd.to_numeric, errors="coerce")
            X_imp = imputer.transform(X)
            ml    = float(model.predict(X_imp)[0])
        except Exception:
            ml = float("nan")

        hybrid  = 0.60 * actual + 0.40 * ml if not np.isnan(ml) else actual
        diff    = abs(actual - ml) if not np.isnan(ml) else float("nan")
        pct_err = (diff / actual * 100) if (not np.isnan(diff) and actual != 0) else float("nan")

        rows_out.append({
            "Company":         company,
            "Actual_AHP":      round(actual, 4),
            "Predicted_ML":    round(ml, 4) if not np.isnan(ml) else None,
            "Hybrid_Score":    round(hybrid, 4),
            "Abs_Difference":  round(diff, 4) if not np.isnan(diff) else None,
            "Pct_Error":       round(pct_err, 2) if not np.isnan(pct_err) else None,
            "Actual_Grade":    grade_from_score(actual)[0],
            "Predicted_Grade": grade_from_score(ml)[0] if not np.isnan(ml) else "NA",
            "Hybrid_Grade":    grade_from_score(hybrid)[0],
        })

    return pd.DataFrame(rows_out)


# ══════════════════════════════════════════════════════════════════
# 15. STATISTICAL VALIDATION  (Req D)
# ══════════════════════════════════════════════════════════════════

def compute_model_statistics(actual: pd.Series, predicted: pd.Series) -> Dict[str, float]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    mask = ~(actual.isna() | predicted.isna())
    a    = actual[mask].astype(float)
    p    = predicted[mask].astype(float)
    if len(a) < 2:
        return {"mae": float("nan"), "rmse": float("nan"), "r2": float("nan"), "mape": float("nan"), "n": len(a)}
    return {
        "mae":  float(mean_absolute_error(a, p)),
        "rmse": float(np.sqrt(mean_squared_error(a, p))),
        "r2":   float(r2_score(a, p)),
        "mape": float(np.mean(np.abs((a - p) / (a + 1e-9))) * 100),
        "n":    int(len(a)),
    }


# ══════════════════════════════════════════════════════════════════
# 16. DATAFRAME UTILITIES
# ══════════════════════════════════════════════════════════════════

def standardize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names, coerce numerics, ensure company name.
    Handles both dataset format (header row 1) and direct format.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()

    # If first row looks like a sub-header (all strings, no numeric), skip it
    if out.shape[0] > 0:
        first_row = out.iloc[0]
        if first_row.dtype == object and all(
            isinstance(v, str) or (isinstance(v, float) and np.isnan(v))
            for v in first_row.values
        ):
            # Check if it's actually a data row or a header row
            has_company = any(str(c).lower() in {"company name", "company", "name"} for c in out.columns)
            if not has_company:
                out.columns = [normalize_colname(c) for c in out.iloc[0]]
                out = out.iloc[1:].reset_index(drop=True)

    out.columns = [normalize_colname(c) for c in out.columns]

    # Ensure company name column
    if "company name" not in out.columns:
        for cand in ["company", "name", "entity name", "borrower name"]:
            if cand in out.columns:
                out["company name"] = out[cand]
                break
    if "company name" not in out.columns:
        out["company name"] = [f"Company_{i+1}" for i in range(len(out))]

    out["company name"] = out["company name"].apply(clean_company_name)

    # Columns that should stay as text (not coerced to numeric)
    cat_cols = {
        "company name", "customer profile", "industry outlook",
        "compliance risk", "customer concentration", "supplier concentration",
        "gst filing regularity", "gst sales pattern", "esg risk level",
        "npa risk flag", "risk category", "sector", "region",
        "financial year", "gst sales pattern",
    }

    for c in out.columns:
        if c not in cat_cols:
            out[c] = out[c].apply(parse_numeric_cell)

    return out


def ensure_derived_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure gst_seasonality column is present."""
    if df is None or df.empty:
        return df
    out = df.copy()
    if "gst seasonality" not in out.columns:
        out["gst seasonality"] = out.apply(compute_gst_seasonality, axis=1)
    return out


def clean_one_sheet_df(raw_df: pd.DataFrame, sheet_name: str) -> Optional[pd.DataFrame]:
    """
    Clean Excel sheet → 1 row per company for training.
    Handles MSME_Credit_Risk_Dataset_COMPLETE.xlsx format with header=1.
    """
    if raw_df is None or raw_df.empty:
        return None

    df = raw_df.copy()

    # Handle merged header: if columns are "COMPANY INFO", "Unnamed:1" etc.
    # then actual data headers are in row 0
    first_col = str(df.columns[0]).strip()
    if first_col in {"COMPANY INFO", "Unnamed: 0"} or "COMPANY INFO" in first_col:
        df.columns = [normalize_colname(c) for c in df.iloc[0]]
        df = df.iloc[1:].reset_index(drop=True)
    else:
        df.columns = [normalize_colname(c) for c in df.columns]

    # Ensure company name
    if "company name" not in df.columns:
        for cand in ["company", "name", "entity name", "borrower name"]:
            if cand in df.columns:
                df["company name"] = df[cand]
                break
    if "company name" not in df.columns:
        return None

    tmp = df.copy()
    tmp["company name"] = tmp["company name"].astype(str).str.strip()
    bad_names = tmp["company name"].str.lower().isin(
        SPECIAL_VALUES | {"company name", "nan", "company info", "financial metrics",
                          "banking & creditworthiness", "business health & risk factors"}
    )
    tmp = tmp.loc[~bad_names].copy()
    if tmp.empty:
        return None

    # Columns to keep as categorical
    cat_cols = {
        "company name", "customer profile", "industry outlook", "compliance risk",
        "customer concentration", "supplier concentration", "gst filing regularity",
        "gst sales pattern", "esg risk level", "npa risk flag", "risk category",
        "sector", "financial year", "region",
    }

    for col in tmp.columns:
        if col in cat_cols:
            tmp[col] = tmp[col].astype(str).str.strip()
            tmp.loc[tmp[col].str.lower().isin(SPECIAL_VALUES), col] = float("nan")
        else:
            tmp[col] = tmp[col].apply(parse_numeric_cell)

    # Drop AHP pre-computed columns (avoid data leakage in training)
    leakage_cols = [c for c in tmp.columns if any(
        kw in c for kw in ["ahp", "score (1-5)", "risk category", "npa risk flag",
                            "probability of default", "default flag", "weighted score",
                            "financial metrics score", "banking score", "business health score"]
    )]
    tmp = tmp.drop(columns=[c for c in leakage_cols if c in tmp.columns], errors="ignore")

    tmp = clean_extreme_outliers(tmp, [c for c in tmp.columns if c not in cat_cols], threshold=10)

    tmp["company name"] = tmp["company name"].apply(clean_company_name)
    tmp = tmp.dropna(subset=["company name"]).copy()
    if tmp.empty:
        return None

    # Aggregate: numeric → mean, categorical → mode
    num_cols = [c for c in tmp.columns if c not in cat_cols and c != "company name"]
    agg: Dict[str, Any] = {c: "mean" for c in num_cols if c in tmp.columns}
    for cc in cat_cols - {"company name"}:
        if cc in tmp.columns:
            agg[cc] = mode_or_nan

    out = tmp.groupby("company name", as_index=False).agg(agg)
    out["source_sheet"] = sheet_name
    return out


# ══════════════════════════════════════════════════════════════════
# 17. SCORECARD BUILDER
# ══════════════════════════════════════════════════════════════════

def build_scorecard(pred_df: pd.DataFrame) -> pd.DataFrame:
    df = pred_df.copy()
    df["Predicted Score"] = pd.to_numeric(df["Predicted Score"], errors="coerce")

    def _grade(score):
        if pd.isna(score): return "NA"
        if score >= 4.0:   return "A"
        if score >= 3.3:   return "B"
        if score >= 2.5:   return "C"
        return "D"

    df["Grade_Code"] = df["Predicted Score"].apply(_grade)
    df["Grade"]      = df["Grade_Code"].map({
        "A": "A (Low Risk)", "B": "B (Moderate)", "C": "C (High Risk)", "D": "D (Reject)", "NA": "NA"
    })
    df["Decision"]   = df["Grade_Code"].map({"A": "APPROVE", "B": "APPROVE", "C": "REVIEW", "D": "REJECT", "NA": "REVIEW"})
    df["Risk Band"]  = df["Grade_Code"].map({"A": "LOW RISK", "B": "MODERATE RISK", "C": "HIGH RISK", "D": "REJECT", "NA": "REVIEW"})

    df = df.sort_values("Predicted Score", ascending=False).reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    return df.drop(columns=["Grade_Code"])