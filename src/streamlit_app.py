# from __future__ import annotations

# import json
# import logging
# import sys
# from dataclasses import dataclass
# from datetime import datetime
# from io import BytesIO
# from pathlib import Path
# from typing import Any, Dict, Optional, Tuple

# import joblib
# import numpy as np
# import pandas as pd
# import streamlit as st

# # ----------------------------
# # ✅ Robust project path setup
# # ----------------------------
# THIS_FILE_DIR = Path(__file__).resolve().parent
# ROOT_DIR = THIS_FILE_DIR.parent if (THIS_FILE_DIR.name.lower() == "src") else THIS_FILE_DIR

# SRC_DIR = ROOT_DIR / "src"
# MODELS_DIR = ROOT_DIR / "models"
# OUTPUT_DIR = ROOT_DIR / "output"
# LOGS_DIR = ROOT_DIR / "logs"

# MODELS_DIR.mkdir(exist_ok=True)
# OUTPUT_DIR.mkdir(exist_ok=True)
# LOGS_DIR.mkdir(exist_ok=True)

# if SRC_DIR.exists():
#     sys.path.insert(0, str(SRC_DIR))
# else:
#     sys.path.insert(0, str(ROOT_DIR))

# from common import (  # noqa: E402
#     categorical_mappings,
#     category_metrics,
#     column_to_criteria_key,
#     compute_ahp_score,
#     metric_weights,
#     normalize_colname,
#     score_metric,
#     submetric_weights,
# )

# try:
#     from mcdm import topsis_score, vikor_score  # noqa: E402
# except Exception:
#     topsis_score = None
#     vikor_score = None

# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s | %(levelname)s | %(message)s",
#     handlers=[
#         logging.FileHandler(LOGS_DIR / "app.log", encoding="utf-8"),
#         logging.StreamHandler(),
#     ],
# )
# logger = logging.getLogger("msme_scorecard_app")

# st.set_page_config(
#     page_title="MSME Credit Scorecard",
#     page_icon="🏦",
#     layout="wide",
#     initial_sidebar_state="expanded",
# )

# NAVY = "#0B1F3B"
# NAVY_2 = "#0F2A4D"
# ACCENT = "#1B4DFF"
# BG = "#F6F8FB"
# CARD = "#FFFFFF"
# BORDER = "rgba(15, 42, 77, 0.12)"
# TEXT = "#0B1320"
# MUTED = "rgba(11, 19, 32, 0.68)"


# def inject_css():
#     st.markdown(
#         f"""
# <style>
#     .stApp {{
#         background: {BG};
#         color: {TEXT};
#     }}
#     header, footer {{ visibility: hidden; height: 0px; }}
#     .block-container {{
#         padding-top: 1.2rem;
#         padding-bottom: 2rem;
#         max-width: 1200px;
#     }}

#     section[data-testid="stSidebar"] {{
#         background: linear-gradient(180deg, {NAVY} 0%, {NAVY_2} 100%);
#         border-right: 1px solid rgba(255,255,255,0.10);
#         min-width: 250px !important;
#         max-width: 250px !important;
#         transform: none !important;
#         visibility: visible !important;
#         display: block !important;
#     }}
#     section[data-testid="stSidebar"] * {{
#         color: white !important;
#     }}

#     .sidebar-title {{
#         font-size: 18px;
#         font-weight: 800;
#         margin: 10px 0 2px 0;
#     }}
#     .sidebar-sub {{
#         font-size: 12px;
#         opacity: 0.78;
#         margin: 0 0 12px 0;
#         line-height: 1.35;
#     }}

#     .topbar {{
#         background: {CARD};
#         border: 1px solid {BORDER};
#         border-radius: 18px;
#         padding: 16px 18px;
#         margin: 4px 0 14px 0;
#         box-shadow: 0 8px 20px rgba(11,31,59,0.06);
#     }}
#     .title {{
#         font-size: 22px;
#         font-weight: 900;
#         margin: 0;
#         letter-spacing: 0.2px;
#         color: {NAVY_2};
#     }}

#     .card {{
#         background: {CARD};
#         border: 1px solid {BORDER};
#         border-radius: 18px;
#         padding: 16px;
#         box-shadow: 0 8px 20px rgba(11,31,59,0.05);
#         margin-bottom: 12px;
#     }}

#     .section-h {{
#         font-weight: 900;
#         font-size: 14px;
#         margin: 0 0 10px 0;
#         color: {NAVY_2};
#         letter-spacing: 0.2px;
#     }}

#     .kpi-wrap {{
#         display: grid;
#         grid-template-columns: repeat(4, minmax(0, 1fr));
#         gap: 12px;
#     }}
#     @media (max-width: 1100px) {{
#         .kpi-wrap {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
#     }}
#     .kpi {{
#         background: {CARD};
#         border: 1px solid {BORDER};
#         border-radius: 16px;
#         padding: 14px 14px;
#         box-shadow: 0 8px 18px rgba(11,31,59,0.05);
#     }}
#     .kpi .label {{
#         font-size: 12px;
#         color: {MUTED};
#         margin-bottom: 6px;
#         font-weight: 700;
#     }}
#     .kpi .value {{
#         font-size: 24px;
#         font-weight: 950;
#         color: {NAVY_2};
#     }}
#     .kpi .tag {{
#         font-size: 12px;
#         margin-top: 6px;
#         font-weight: 800;
#         color: {ACCENT};
#     }}

#     .stButton>button {{
#         border-radius: 12px !important;
#         font-weight: 900 !important;
#     }}
#     .stButton>button[kind="primary"] {{
#         background: {ACCENT} !important;
#     }}

#     .strength-box {{
#         background-color: #d4edda;
#         border-left: 5px solid #28a745;
#         padding: 1rem;
#         margin: 0.8rem 0;
#         border-radius: 8px;
#     }}
#     .improvement-box {{
#         background-color: #fff3cd;
#         border-left: 5px solid #ffc107;
#         padding: 1rem;
#         margin: 0.8rem 0;
#         border-radius: 8px;
#     }}
#     .action-box {{
#         background-color: #d1ecf1;
#         border-left: 5px solid #17a2b8;
#         padding: 1rem;
#         margin: 0.8rem 0;
#         border-radius: 8px;
#     }}
# </style>
# """,
#         unsafe_allow_html=True,
#     )


# inject_css()

# # session state
# if "results" not in st.session_state:
#     st.session_state.results = None
# if "breakdown" not in st.session_state:
#     st.session_state.breakdown = None
# if "input_data" not in st.session_state:
#     st.session_state.input_data = {}


# @st.cache_resource
# def load_model_artifacts():
#     model_path = MODELS_DIR / "ahp_prediction_model.pkl"
#     imp_path = MODELS_DIR / "ahp_imputer.pkl"
#     feat_path = MODELS_DIR / "ahp_features.pkl"

#     if not (model_path.exists() and imp_path.exists() and feat_path.exists()):
#         return None, None, None, (
#             "Model artifacts missing.\n\n"
#             "Fix:\n"
#             "1) Put dataset Excel (.xlsx) in project root\n"
#             "2) Run:  python src/train.py   (or python train.py if flat)\n"
#             "3) Run:  streamlit run src/streamlit_app.py  (or streamlit run streamlit_app.py)\n"
#         )

#     model = joblib.load(model_path)
#     imputer = joblib.load(imp_path)
#     features = joblib.load(feat_path)
#     return model, imputer, features, None


# def read_model_metrics() -> Optional[dict]:
#     candidates = [MODELS_DIR / "train_meta.json", MODELS_DIR / "model_metrics.json"]
#     for p in candidates:
#         if p.exists():
#             try:
#                 return json.loads(p.read_text(encoding="utf-8"))
#             except Exception:
#                 return None
#     return None


# def export_excel(df: pd.DataFrame, sheet_name: str = "Score_Result") -> bytes:
#     buffer = BytesIO()
#     with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
#         df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
#     return buffer.getvalue()


# def grade_from_score(score: float):
#     if pd.isna(score):
#         return "NA", "REVIEW", "REVIEW"
#     if score >= 4.0:
#         return "A", "APPROVE", "LOW RISK"
#     if score >= 3.3:
#         return "B", "APPROVE", "MODERATE RISK"
#     if score >= 2.5:
#         return "C", "REVIEW", "HIGH RISK"
#     return "D", "REJECT", "VERY HIGH RISK"


# def _map_categoricals(df: pd.DataFrame) -> pd.DataFrame:
#     for col, mapping in categorical_mappings.items():
#         c = normalize_colname(col)
#         if c in df.columns:
#             df[c] = df[c].map(lambda v: mapping.get(v, 3) if isinstance(v, str) else v)
#     return df


# def calculate_score_breakdown(row: pd.Series) -> Dict[str, Any]:
#     breakdown: Dict[str, Any] = {}
#     for category, cat_weight in metric_weights.items():
#         cat_score = 0.0
#         cat_w_used = 0.0
#         metric_rows = []

#         for metric in category_metrics.get(category, []):
#             m = normalize_colname(metric)
#             if m in row.index:
#                 criteria_key = column_to_criteria_key.get(m, m)
#                 w = float(submetric_weights.get(category, {}).get(criteria_key, 0.0))
#                 s = float(score_metric(m, row.get(m, np.nan)))
#                 cat_score += s * w
#                 cat_w_used += w
#                 metric_rows.append(
#                     {
#                         "Metric": criteria_key,
#                         "Value": row.get(m, np.nan),
#                         "Score(1-5)": s,
#                         "Weight": w,
#                     }
#                 )

#         normalized = (cat_score / cat_w_used) if cat_w_used > 0 else 3.0
#         breakdown[category] = {
#             "CategoryScore": float(normalized),
#             "CategoryWeight": float(cat_weight),
#             "WeightedContribution": float(normalized * cat_weight),
#             "Metrics": metric_rows,
#         }
#     return breakdown


# def predict_single_company(
#     input_dict: Dict[str, Any],
#     model,
#     imputer,
#     feature_cols: list[str],
# ) -> Tuple[float, float, float, str, str, str, Dict[str, Any]]:
#     clean = {normalize_colname(k): v for k, v in (input_dict or {}).items()}
#     df = pd.DataFrame([clean])

#     ahp_score = float(compute_ahp_score(df.iloc[0]))
#     df = _map_categoricals(df)

#     for col in feature_cols:
#         if col not in df.columns:
#             df[col] = np.nan

#     X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
#     X_imp = imputer.transform(X)
#     ml_score = float(model.predict(X_imp)[0])

#     hybrid_score = (0.60 * ahp_score) + (0.40 * ml_score)
#     grade, decision, risk = grade_from_score(hybrid_score)
#     breakdown = calculate_score_breakdown(df.iloc[0])

#     logger.info(
#         "Single score computed | AHP=%.4f ML=%.4f Hybrid=%.4f Grade=%s",
#         ahp_score,
#         ml_score,
#         hybrid_score,
#         grade,
#     )
#     return ml_score, ahp_score, hybrid_score, grade, decision, risk, breakdown


# # -----------------------------------------
# # ✅ PDF charts (FIXED: force Agg backend)
# # -----------------------------------------
# def _make_category_bar_chart(breakdown: Dict[str, Any]) -> BytesIO:
#     """
#     Returns an in-memory PNG chart (matplotlib) for reportlab PDF.
#     Uses Agg backend to work headless on Windows/Streamlit.
#     """
#     import matplotlib

#     matplotlib.use("Agg")  # ✅ IMPORTANT
#     import matplotlib.pyplot as plt  # noqa: E402

#     cats = list(breakdown.keys())
#     contrib = [float(breakdown[c]["WeightedContribution"]) for c in cats]

#     fig = plt.figure(figsize=(8.0, 3.0))
#     ax = fig.add_subplot(111)
#     ax.bar(cats, contrib)
#     ax.set_title("Category Contribution (AHP)")
#     ax.set_ylabel("Weighted Contribution")
#     ax.tick_params(axis="x", rotation=20)

#     buf = BytesIO()
#     fig.tight_layout()
#     fig.savefig(buf, format="png", dpi=160)
#     plt.close(fig)
#     buf.seek(0)
#     return buf


# def _make_method_chart(scores: Dict[str, Any]) -> BytesIO:
#     import matplotlib

#     matplotlib.use("Agg")  # ✅ IMPORTANT
#     import matplotlib.pyplot as plt  # noqa: E402

#     labels = ["AHP", "ML", "Hybrid"]
#     vals = [float(scores["ahp"]), float(scores["ml"]), float(scores["hybrid"])]

#     fig = plt.figure(figsize=(6.5, 3.0))
#     ax = fig.add_subplot(111)
#     ax.bar(labels, vals)
#     ax.set_title("Method Comparison")
#     ax.set_ylabel("Score (0-5)")

#     buf = BytesIO()
#     fig.tight_layout()
#     fig.savefig(buf, format="png", dpi=160)
#     plt.close(fig)
#     buf.seek(0)
#     return buf


# def build_pdf_report(
#     company_name: str,
#     inputs: Dict[str, Any],
#     scores: Dict[str, Any],
#     breakdown: Dict[str, Any],
#     recommendations: Dict[str, list],
#     model_metrics: Optional[dict] = None,
# ) -> bytes:
#     try:
#         from reportlab.lib import colors
#         from reportlab.lib.pagesizes import A4
#         from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
#         from reportlab.lib.units import cm
#         from reportlab.platypus import (
#             Image,
#             PageBreak,
#             Paragraph,
#             SimpleDocTemplate,
#             Spacer,
#             Table,
#             TableStyle,
#         )
#     except Exception as e:
#         raise RuntimeError("PDF export requires reportlab. Install: pip install reportlab") from e

#     buffer = BytesIO()
#     doc = SimpleDocTemplate(
#         buffer,
#         pagesize=A4,
#         leftMargin=1.6 * cm,
#         rightMargin=1.6 * cm,
#         topMargin=2.2 * cm,
#         bottomMargin=1.6 * cm,
#         title="MSME Credit Scorecard Report",
#     )

#     styles = getSampleStyleSheet()
#     H1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=16, leading=20, textColor=colors.HexColor(NAVY_2))
#     H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12, leading=15, textColor=colors.HexColor(NAVY_2))
#     BODY = ParagraphStyle("BODY", parent=styles["BodyText"], fontSize=10, leading=13)

#     generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

#     def _header_footer(canvas, doc_):
#         canvas.saveState()
#         w, h = A4
#         canvas.setFillColor(colors.HexColor(NAVY_2))
#         canvas.rect(0, h - 50, w, 50, fill=1, stroke=0)
#         canvas.setFillColor(colors.white)
#         canvas.setFont("Helvetica-Bold", 11)
#         canvas.drawString(1.6 * cm, h - 30, "MSME Credit Scorecard Report")
#         canvas.setFont("Helvetica", 9)
#         canvas.drawRightString(w - 1.6 * cm, h - 20, f"Generated: {generated_at}")
#         canvas.setFillColor(colors.HexColor("#6B7280"))
#         canvas.drawRightString(w - 1.6 * cm, 1.0 * cm, f"Page {doc_.page}")
#         canvas.restoreState()

#     story = []

#     # -------- Page 1: Summary
#     story.append(Spacer(1, 10))
#     story.append(Paragraph("Executive Summary", H1))
#     story.append(Spacer(1, 8))
#     story.append(Paragraph(f"Company: <b>{(company_name or '').strip() or 'NA'}</b>", BODY))
#     story.append(Paragraph(f"Report Time: <b>{generated_at}</b>", BODY))
#     story.append(Spacer(1, 10))

#     score_table = Table(
#         [
#             ["Final Score (0-5)", f"{scores['hybrid']:.2f}"],
#             ["Grade", scores["grade"]],
#             ["Decision", scores["decision"]],
#             ["Risk Band", scores["risk"]],
#             ["AHP Score", f"{scores['ahp']:.2f}"],
#             ["ML Score", f"{scores['ml']:.2f}"],
#         ],
#         colWidths=[7.2 * cm, 8.2 * cm],
#     )
#     score_table.setStyle(
#         TableStyle(
#             [
#                 ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF2FF")),
#                 ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D7DCE5")),
#                 ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
#                 ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
#                 ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FBFCFF")]),
#             ]
#         )
#     )
#     story.append(score_table)
#     story.append(Spacer(1, 12))

#     # Charts (method + contribution) ✅ FIX: show real error text in PDF + log it
#     try:
#         method_png = _make_method_chart(scores)
#         cat_png = _make_category_bar_chart(breakdown)

#         story.append(Paragraph("Visual Summary", H2))
#         story.append(Spacer(1, 6))
#         story.append(Image(method_png, width=15.5 * cm, height=6.5 * cm))
#         story.append(Spacer(1, 6))
#         story.append(Image(cat_png, width=15.5 * cm, height=6.5 * cm))
#     except Exception as e:
#         logger.exception("Chart generation failed for PDF")
#         story.append(Paragraph(f"Charts could not be generated: {str(e)}", BODY))

#     story.append(PageBreak())

#     # -------- Page 2: Category breakdown
#     story.append(Paragraph("Category Breakdown (AHP)", H1))
#     story.append(Spacer(1, 8))

#     cat_rows = [["Category", "Score", "Weight", "Contribution"]]
#     for cat, v in breakdown.items():
#         cat_rows.append(
#             [
#                 cat,
#                 f"{v['CategoryScore']:.2f}",
#                 f"{v['CategoryWeight']:.2f}",
#                 f"{v['WeightedContribution']:.2f}",
#             ]
#         )
#     cat_table = Table(cat_rows, colWidths=[7.0 * cm, 2.6 * cm, 2.6 * cm, 3.3 * cm])
#     cat_table.setStyle(
#         TableStyle(
#             [
#                 ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF2FF")),
#                 ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
#                 ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D7DCE5")),
#                 ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FBFCFF")]),
#             ]
#         )
#     )
#     story.append(cat_table)
#     story.append(Spacer(1, 12))

#     story.append(Paragraph("Recommendations", H2))
#     story.append(Spacer(1, 6))

#     def _bullets(title: str, items: list):
#         story.append(Paragraph(f"<b>{title}</b>", BODY))
#         if not items:
#             story.append(Paragraph("NA", BODY))
#             story.append(Spacer(1, 4))
#             return
#         for it in items[:10]:
#             story.append(Paragraph(f"• {it}", BODY))
#         story.append(Spacer(1, 6))

#     _bullets("Strengths", recommendations.get("strengths", []))
#     _bullets("Areas for Improvement", recommendations.get("improvements", []))
#     _bullets("Recommended Actions", recommendations.get("actions", []))

#     story.append(PageBreak())

#     # -------- Page 3: Inputs + model stats
#     story.append(Paragraph("Input Snapshot", H1))
#     story.append(Spacer(1, 8))

#     in_rows = [["Field", "Value"]]
#     for k, v in inputs.items():
#         in_rows.append([str(k), "" if v is None else str(v)])
#     in_table = Table(in_rows, colWidths=[7.2 * cm, 8.2 * cm])
#     in_table.setStyle(
#         TableStyle(
#             [
#                 ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF2FF")),
#                 ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
#                 ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D7DCE5")),
#                 ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FBFCFF")]),
#             ]
#         )
#     )
#     story.append(in_table)
#     story.append(Spacer(1, 12))

#     story.append(Paragraph("Model Statistics", H2))
#     story.append(Spacer(1, 6))

#     if model_metrics:
#         mm_rows = [
#             ["Metric", "Value"],
#             ["MAE", str(model_metrics.get("mae", "NA"))],
#             ["RMSE", str(model_metrics.get("rmse", "NA"))],
#             ["R²", str(model_metrics.get("r2", "NA"))],
#             ["CV Mean", str(model_metrics.get("cv_mean", "NA"))],
#             ["CV Std", str(model_metrics.get("cv_std", "NA"))],
#         ]
#         mm_table = Table(mm_rows, colWidths=[7.2 * cm, 8.2 * cm])
#         mm_table.setStyle(
#             TableStyle(
#                 [
#                     ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF2FF")),
#                     ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
#                     ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D7DCE5")),
#                     ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FBFCFF")]),
#                 ]
#             )
#         )
#         story.append(mm_table)
#     else:
#         story.append(Paragraph("Model metrics not found. Run training to generate model_metrics.json", BODY))

#     doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
#     return buffer.getvalue()


# def get_recommendations(grade: str, risk: str, breakdown: Dict[str, Any]) -> Dict[str, list]:
#     recommendations = {"strengths": [], "improvements": [], "actions": []}

#     if grade in ["A", "B"]:
#         recommendations["strengths"].append("Strong overall financial position")
#         recommendations["strengths"].append("Meets credit policy standards for approval")
#     else:
#         recommendations["strengths"].append("Application under detailed review")

#     for category, data in breakdown.items():
#         score = data["CategoryScore"]
#         if score >= 4.0:
#             recommendations["strengths"].append(f"{category}: Excellent performance ({score:.1f}/5)")
#         elif score < 3.0:
#             recommendations["improvements"].append(f"{category}: Needs improvement ({score:.1f}/5)")

#     for category, data in breakdown.items():
#         score = data["CategoryScore"]
#         if score < 3.5:
#             if "Financial" in category:
#                 recommendations["actions"].append("Review revenue growth strategies and profitability margins")
#                 recommendations["actions"].append("Optimize working capital management")
#             elif "Banking" in category or "Credit" in category:
#                 recommendations["actions"].append("Improve liquidity ratios (Quick/Current Ratio)")
#                 recommendations["actions"].append("Consider debt restructuring to improve D/E ratio")
#             elif "Business" in category:
#                 recommendations["actions"].append("Diversify customer base to reduce concentration risk")
#             elif "Risk" in category or "Advanced" in category:
#                 recommendations["actions"].append("Maintain clean compliance record")
#                 recommendations["actions"].append("Stabilize quarterly GST revenue patterns")

#     # ✅ FIX: avoid emoji in PDF (reportlab font issues)
#     if risk == "VERY HIGH RISK":
#         recommendations["actions"].append("Require additional collateral or guarantees (High Risk)")
#         recommendations["actions"].append("Implement monthly monitoring and reporting (High Risk)")
#     elif risk == "HIGH RISK":
#         recommendations["actions"].append("Require additional collateral or guarantees (High Risk)")
#         recommendations["actions"].append("Enhanced due diligence recommended")
#     elif risk == "MODERATE RISK":
#         recommendations["actions"].append("Quarterly performance review recommended")

#     recommendations["strengths"] = list(dict.fromkeys(recommendations["strengths"]))
#     recommendations["improvements"] = list(dict.fromkeys(recommendations["improvements"]))
#     recommendations["actions"] = list(dict.fromkeys(recommendations["actions"]))
#     return recommendations


# @dataclass
# class Inputs:
#     company_name: str
#     revenue_growth: float
#     ebitda_margin: float
#     ebit_margin: float
#     roe: float
#     roce: float
#     dso: float
#     receivables_turnover: float
#     working_capital_ratio: float
#     quick_ratio: float
#     current_ratio: float
#     de_ratio: float
#     interest_coverage: float
#     dsr: float
#     business_vintage: float
#     altman_z: float
#     customer_profile: str
#     industry_outlook: str
#     compliance_risk: str
#     gst_q1: float
#     gst_q2: float
#     gst_q3: float
#     gst_q4: float
#     customer_concentration: float
#     supplier_concentration: float


# def ui_topbar():
#     st.markdown(
#         """
# <div class="topbar">
#   <div class="title">🏦 MSME Credit Scorecard System</div>
# </div>
# """,
#         unsafe_allow_html=True,
#     )


# def input_number(label: str, key: str, min_value: Optional[float] = None, max_value: Optional[float] = None) -> float:
#     return float(
#         st.number_input(
#             label=label,
#             key=key,
#             value=float(st.session_state.get(key, 0.0)),
#             min_value=min_value,
#             max_value=max_value,
#             step=0.01,
#             format="%.2f",
#         )
#     )


# def score_calculator_page(model, imputer, features):
#     ui_topbar()

#     if st.session_state.results is not None:
#         show_results_page()
#         return

#     st.markdown("<div class='card'>", unsafe_allow_html=True)
#     st.text_input("Company Name", key="company_name", value=str(st.session_state.get("company_name", "")).strip())
#     st.markdown("</div>", unsafe_allow_html=True)

#     tab1, tab2, tab3, tab4 = st.tabs(["Financial Metrics", "Banking & Credit", "Business Health", "Advanced Risk"])

#     with tab1:
#         st.markdown("<div class='card'>", unsafe_allow_html=True)
#         c1, c2, c3 = st.columns(3)
#         with c1:
#             input_number("Revenue Growth (%)", "revenue_growth")
#             input_number("EBITDA Margin (%)", "ebitda_margin")
#             input_number("EBIT Margin (%)", "ebit_margin")
#         with c2:
#             input_number("ROE (%)", "roe")
#             input_number("ROCE (%)", "roce")
#             input_number("Working Capital Ratio", "working_capital_ratio")
#         with c3:
#             input_number("DSO (Days)", "dso", min_value=0.0)
#             input_number("Receivables Turnover", "receivables_turnover", min_value=0.0)
#             input_number("Altman Z-Score", "altman_z")
#         st.markdown("</div>", unsafe_allow_html=True)
#         st.button("Next →", type="primary", use_container_width=True, key="next_1")
#         st.info("💡 Click on the **Banking & Credit** tab above to continue")

#     with tab2:
#         st.markdown("<div class='card'>", unsafe_allow_html=True)
#         c1, c2, c3 = st.columns(3)
#         with c1:
#             input_number("Quick Ratio", "quick_ratio", min_value=0.0)
#             input_number("Current Ratio", "current_ratio", min_value=0.0)
#         with c2:
#             input_number("D/E Ratio", "de_ratio", min_value=0.0)
#             input_number("Interest Coverage Ratio", "interest_coverage")
#         with c3:
#             input_number("DSR (Debt Service Ratio)", "dsr", min_value=0.0)
#         st.markdown("</div>", unsafe_allow_html=True)
#         st.button("Next →", type="primary", use_container_width=True, key="next_2")
#         st.info("💡 Click on the **Business Health** tab above to continue")

#     with tab3:
#         st.markdown("<div class='card'>", unsafe_allow_html=True)
#         c1, c2 = st.columns(2)
#         with c1:
#             input_number("Business Vintage (Years)", "business_vintage", min_value=0.0)
#         with c2:
#             st.selectbox(
#                 "Customer Profile",
#                 ["Large Clients", "Mid-Sized Clients", "Mixed Clients", "Small Clients", "Unstable Clients"],
#                 key="customer_profile",
#             )
#             st.selectbox(
#                 "Industry Outlook",
#                 ["Strong Growth", "Moderate Growth", "Stable", "Declining", "Severe Decline"],
#                 key="industry_outlook",
#             )
#         st.markdown("</div>", unsafe_allow_html=True)
#         st.button("Next →", type="primary", use_container_width=True, key="next_3")
#         st.info("💡 Click on the **Advanced Risk** tab above to continue")

#     with tab4:
#         st.markdown("<div class='card'>", unsafe_allow_html=True)
#         st.selectbox("Compliance Risk", ["Clean", "Good", "Average", "Poor", "High Risk"], key="compliance_risk")

#         c1, c2 = st.columns(2)
#         with c1:
#             input_number("GST Q1 (Apr-Jun)", "gst_q1", min_value=0.0)
#             input_number("GST Q2 (Jul-Sep)", "gst_q2", min_value=0.0)
#         with c2:
#             input_number("GST Q3 (Oct-Dec)", "gst_q3", min_value=0.0)
#             input_number("GST Q4 (Jan-Mar)", "gst_q4", min_value=0.0)

#         c3, c4 = st.columns(2)
#         with c3:
#             input_number("Customer Concentration (%)", "customer_concentration", min_value=0.0, max_value=100.0)
#         with c4:
#             input_number("Supplier Concentration (%)", "supplier_concentration", min_value=0.0, max_value=100.0)

#         st.markdown("</div>", unsafe_allow_html=True)

#         if st.button("Calculate Score", type="primary", use_container_width=True, key="calc_score_btn"):
#             input_data = {
#                 "company name": st.session_state.get("company_name", ""),
#                 "revenue growth": st.session_state.get("revenue_growth", 0.0),
#                 "ebitda margin": st.session_state.get("ebitda_margin", 0.0),
#                 "ebit margin": st.session_state.get("ebit_margin", 0.0),
#                 "roe": st.session_state.get("roe", 0.0),
#                 "roce": st.session_state.get("roce", 0.0),
#                 "dso": st.session_state.get("dso", 0.0),
#                 "receivable turnover": st.session_state.get("receivables_turnover", 0.0),
#                 "working capital ratio": st.session_state.get("working_capital_ratio", 0.0),
#                 "quick ratio": st.session_state.get("quick_ratio", 0.0),
#                 "current ratio": st.session_state.get("current_ratio", 0.0),
#                 "d/e ratio": st.session_state.get("de_ratio", 0.0),
#                 "interest coverage ratio": st.session_state.get("interest_coverage", 0.0),
#                 "dsr": st.session_state.get("dsr", 0.0),
#                 "business vintage": st.session_state.get("business_vintage", 0.0),
#                 "altman z score": st.session_state.get("altman_z", 0.0),
#                 "customer profile": st.session_state.get("customer_profile", "Mixed Clients"),
#                 "industry outlook": st.session_state.get("industry_outlook", "Stable"),
#                 "compliance risk": st.session_state.get("compliance_risk", "Average"),
#                 "gst q1": st.session_state.get("gst_q1", 0.0),
#                 "gst q2": st.session_state.get("gst_q2", 0.0),
#                 "gst q3": st.session_state.get("gst_q3", 0.0),
#                 "gst q4": st.session_state.get("gst_q4", 0.0),
#                 "customer concentration": st.session_state.get("customer_concentration", 0.0),
#                 "supplier concentration": st.session_state.get("supplier_concentration", 0.0),
#             }

#             try:
#                 ml_score, ahp_score, hybrid_score, grade, decision, risk, breakdown = predict_single_company(
#                     input_data, model, imputer, features
#                 )
#                 st.session_state.results = {
#                     "ml": ml_score,
#                     "ahp": ahp_score,
#                     "hybrid": hybrid_score,
#                     "grade": grade,
#                     "decision": decision,
#                     "risk": risk,
#                 }
#                 st.session_state.breakdown = breakdown
#                 st.session_state.input_data = input_data
#                 st.rerun()
#             except Exception as e:
#                 logger.exception("Scoring failed")
#                 st.error(f"Scoring failed: {e}")


# def show_results_page():
#     results = st.session_state.results
#     breakdown = st.session_state.breakdown
#     input_data = st.session_state.input_data

#     st.markdown("<div class='card'>", unsafe_allow_html=True)
#     st.markdown("<div class='section-h'>Result</div>", unsafe_allow_html=True)

#     st.markdown(
#         f"""
# <div class="kpi-wrap">
#   <div class="kpi"><div class="label">Final Score (0-5)</div><div class="value">{results['hybrid']:.2f}</div><div class="tag">Hybrid = 0.60×AHP + 0.40×ML</div></div>
#   <div class="kpi"><div class="label">Grade</div><div class="value">{results['grade']}</div><div class="tag">Policy grade</div></div>
#   <div class="kpi"><div class="label">Decision</div><div class="value">{results['decision']}</div><div class="tag">Recommendation</div></div>
#   <div class="kpi"><div class="label">Risk Band</div><div class="value">{results['risk']}</div><div class="tag">Risk view</div></div>
# </div>
# """,
#         unsafe_allow_html=True,
#     )

#     method_df = pd.DataFrame(
#         {"Method": ["AHP (Rule)", "ML", "Hybrid"], "Score": [results["ahp"], results["ml"], results["hybrid"]]}
#     )
#     st.dataframe(method_df, hide_index=True, use_container_width=True)

#     cat_df = pd.DataFrame(
#         [
#             {
#                 "Category": k,
#                 "Score": v["CategoryScore"],
#                 "Weight": v["CategoryWeight"],
#                 "Contribution": v["WeightedContribution"],
#             }
#             for k, v in breakdown.items()
#         ]
#     )
#     st.markdown("<div class='section-h'>Category Breakdown (AHP)</div>", unsafe_allow_html=True)
#     st.dataframe(cat_df, hide_index=True, use_container_width=True)

#     st.markdown("</div>", unsafe_allow_html=True)

#     recommendations = get_recommendations(results["grade"], results["risk"], breakdown)

#     result_df = pd.DataFrame(
#         [
#             {
#                 "Company": input_data.get("company name", ""),
#                 "Final Score": results["hybrid"],
#                 "Grade": results["grade"],
#                 "Decision": results["decision"],
#                 "Risk Band": results["risk"],
#                 "AHP Score": results["ahp"],
#                 "ML Score": results["ml"],
#                 **input_data,
#             }
#         ]
#     )

#     st.markdown("<div class='card'>", unsafe_allow_html=True)
#     c1, c2, c3 = st.columns(3)

#     with c1:
#         st.download_button(
#             label="Download Excel",
#             data=export_excel(result_df, "Score_Result"),
#             file_name="credit_score_result.xlsx",
#             mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
#             use_container_width=True,
#         )

#     with c2:
#         try:
#             metrics = read_model_metrics()
#             pdf_bytes = build_pdf_report(
#                 company_name=input_data.get("company name", ""),
#                 inputs=input_data,
#                 scores=results,
#                 breakdown=breakdown,
#                 recommendations=recommendations,
#                 model_metrics=metrics,
#             )
#             st.download_button(
#                 label="Download PDF",
#                 data=pdf_bytes,
#                 file_name="credit_score_report.pdf",
#                 mime="application/pdf",
#                 use_container_width=True,
#             )
#         except Exception as e:
#             st.warning(f"PDF generation failed: {e}")

#     with c3:
#         if st.button("🔄 New Assessment", use_container_width=True):
#             st.session_state.results = None
#             st.session_state.breakdown = None
#             st.session_state.input_data = {}
#             st.rerun()

#     st.markdown("</div>", unsafe_allow_html=True)


# def batch_processing_page(model, imputer, features):
#     ui_topbar()
#     st.markdown("<div class='card'>", unsafe_allow_html=True)
#     st.markdown("<div class='section-h'>Batch Processing</div>", unsafe_allow_html=True)

#     uploaded_file = st.file_uploader("Upload Excel (.xlsx)", type=["xlsx"])
#     if not uploaded_file:
#         st.markdown("</div>", unsafe_allow_html=True)
#         return

#     try:
#         sheets = pd.read_excel(uploaded_file, sheet_name=None)
#     except Exception as e:
#         st.error(f"Failed to read Excel: {e}")
#         st.markdown("</div>", unsafe_allow_html=True)
#         return

#     run = st.button("Process & Generate Scorecard", type="primary", use_container_width=True)
#     if not run:
#         st.markdown("</div>", unsafe_allow_html=True)
#         return

#     out_buffer = BytesIO()
#     all_summary = []

#     with pd.ExcelWriter(out_buffer, engine="openpyxl") as writer:
#         for sheet_name, raw_df in sheets.items():
#             if raw_df is None or raw_df.empty:
#                 continue

#             df = raw_df.copy()
#             df.columns = [normalize_colname(c) for c in df.columns]

#             company_col = "company name" if "company name" in df.columns else None
#             if company_col is None:
#                 df["company name"] = [f"Company_{i+1}" for i in range(len(df))]
#                 company_col = "company name"

#             for c in features:
#                 if c not in df.columns:
#                     df[c] = np.nan

#             df = _map_categoricals(df)

#             X = df[features].apply(pd.to_numeric, errors="coerce")
#             X_imp = imputer.transform(X)
#             ml_pred = model.predict(X_imp)

#             ahp = df.apply(lambda r: float(compute_ahp_score(r)), axis=1)
#             hybrid = (0.60 * ahp) + (0.40 * ml_pred)

#             w = {c: 1.0 for c in features}
#             topsis_vals = topsis_score(df[features], w).values if topsis_score is not None else np.full(len(df), np.nan)
#             vikor_vals = vikor_score(df[features], w).values if vikor_score is not None else np.full(len(df), np.nan)

#             score_df = pd.DataFrame(
#                 {
#                     "Company": df[company_col].astype(str).str.strip(),
#                     "AHP_Score": ahp,
#                     "ML_Pred": ml_pred,
#                     "Hybrid_Score": hybrid,
#                     "TOPSIS": topsis_vals,
#                     "VIKOR": vikor_vals,
#                 }
#             )
#             score_df["Grade"], score_df["Decision"], score_df["Risk Band"] = zip(
#                 *score_df["Hybrid_Score"].apply(grade_from_score)
#             )

#             score_df.to_excel(writer, sheet_name=f"Hybrid_{sheet_name[:24]}"[:31], index=False)
#             tmp = score_df.copy()
#             tmp.insert(0, "Source Sheet", sheet_name)
#             all_summary.append(tmp)

#         if all_summary:
#             pd.concat(all_summary, ignore_index=True).to_excel(writer, sheet_name="Summary_All", index=False)

#     st.download_button(
#         "Download Batch Scorecard Excel",
#         data=out_buffer.getvalue(),
#         file_name="Batch_Scorecard.xlsx",
#         mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
#         use_container_width=True,
#     )
#     st.markdown("</div>", unsafe_allow_html=True)


# def model_stats_page():
#     ui_topbar()
#     st.markdown("<div class='card'>", unsafe_allow_html=True)
#     st.markdown("<div class='section-h'>Model Stats</div>", unsafe_allow_html=True)

#     m = read_model_metrics()
#     if not m:
#         st.warning("No model metrics found. Run training to generate model_metrics.json")
#         st.markdown("</div>", unsafe_allow_html=True)
#         return

#     c1, c2, c3 = st.columns(3)
#     c1.metric("MAE", f"{float(m.get('mae', float('nan'))):.4f}")
#     c2.metric("RMSE", f"{float(m.get('rmse', float('nan'))):.4f}")
#     c3.metric("R²", f"{float(m.get('r2', float('nan'))):.4f}")

#     if "cv_mean" in m:
#         st.markdown("<div class='section-h'>Cross Validation</div>", unsafe_allow_html=True)
#         st.write(
#             f"CV Mean R²: {float(m.get('cv_mean', float('nan'))):.4f} ± {float(m.get('cv_std', float('nan'))):.4f}"
#         )

#         if isinstance(m.get("cv_scores", None), list) and m["cv_scores"]:
#             cv_df = pd.DataFrame({"Fold": [f"Fold {i+1}" for i in range(len(m["cv_scores"]))], "R²": m["cv_scores"]})
#             st.dataframe(cv_df, hide_index=True, use_container_width=True)

#     st.markdown("</div>", unsafe_allow_html=True)


# def sidebar_nav() -> str:
#     st.sidebar.markdown("<div class='sidebar-title'>MSME Scorecard</div>", unsafe_allow_html=True)
#     st.sidebar.markdown("<div class='sidebar-sub'>Internal scorecard tool • PDF/Excel export</div>", unsafe_allow_html=True)

#     page = st.sidebar.radio(
#         "Select Page",
#         ["Score Calculator", "Batch Processing", "Model Stats"],
#         index=0,
#         label_visibility="collapsed",
#     )
#     return page


# def main():
#     model, imputer, features, err = load_model_artifacts()
#     page = sidebar_nav()

#     if err:
#         st.error(err)
#         st.stop()

#     if page == "Score Calculator":
#         score_calculator_page(model, imputer, features)
#     elif page == "Batch Processing":
#         batch_processing_page(model, imputer, features)
#     else:
#         model_stats_page()


# if __name__ == "__main__":
#     main()



from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

THIS_DIR   = Path(__file__).resolve().parent
ROOT_DIR   = THIS_DIR.parent if THIS_DIR.name.lower() == "src" else THIS_DIR
MODELS_DIR = THIS_DIR / "models"
OUTPUT_DIR = THIS_DIR / "output"
LOGS_DIR   = THIS_DIR / "logs"
for _d in [MODELS_DIR, OUTPUT_DIR, LOGS_DIR]:
    _d.mkdir(exist_ok=True)

sys.path.insert(0, str(THIS_DIR))

from common import (
    SECTOR_CATEGORY_WEIGHTS, categorical_mappings, category_metrics,
    column_to_criteria_key, compute_ahp_score, detect_red_flags,
    ensure_derived_metrics, get_risk_interpretation, grade_from_score,
    is_auto_reject, metric_weights, normalize_colname, score_metric,
    set_sector, standardize_dataframe, submetric_weights,
)

try:
    from mcdm import topsis_score, vikor_score
except Exception:
    topsis_score = None
    vikor_score  = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "app.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
LOG = logging.getLogger("msme_app")

st.set_page_config(
    page_title="MSME Credit Scorecard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --navy:   #1A3A6B;
    --navy2:  #0F2550;
    --blue:   #2563EB;
    --blue2:  #1D4ED8;
    --gold:   #D4A017;
    --white:  #FFFFFF;
    --bg:     #F5F7FA;
    --card:   #FFFFFF;
    --bdr:    #E2E8F0;
    --bdr2:   #CBD5E1;
    --text:   #0F172A;
    --mid:    #334155;
    --muted:  #64748B;
    --light:  #94A3B8;
    --green:  #15803D;
    --gbg:    #F0FDF4;
    --red:    #DC2626;
    --rbg:    #FEF2F2;
    --org:    #C2410C;
    --obg:    #FFF7ED;
    --amb:    #92400E;
    --abg:    #FFFBEB;
    --r:      8px;
    --r2:     6px;
    --sh:     0 1px 3px rgba(0,0,0,0.08), 0 1px 2px rgba(0,0,0,0.04);
    --sh2:    0 4px 16px rgba(15,37,80,0.12);
}

*, *::before, *::after { box-sizing: border-box; }

.stApp {
    background: var(--bg) !important;
    font-family: 'Inter', sans-serif !important;
    color: var(--text) !important;
    font-size: 14px !important;
}

header[data-testid="stHeader"],
footer,
section[data-testid="stSidebar"],
[data-testid="collapsedControl"],
#MainMenu { display: none !important; visibility: hidden !important; }

.block-container { padding: 0 0 4rem !important; max-width: 100% !important; }

/* NAV */
.topnav {
    background: var(--navy);
    border-bottom: 3px solid var(--gold);
    height: 54px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 32px;
    box-shadow: 0 2px 10px rgba(15,37,80,0.25);
}

.nav-left { display: flex; align-items: center; gap: 14px; }

.nav-icon {
    width: 32px; height: 32px;
    background: var(--gold);
    border-radius: 6px;
    display: flex; align-items: center; justify-content: center;
    font-size: 16px; flex-shrink: 0;
}

.nav-name { font-size: 15px; font-weight: 700; color: #fff; }
.nav-tag  { font-size: 10px; color: rgba(255,255,255,0.45); letter-spacing: 0.5px; margin-top: 1px; }
.nav-date { font-size: 11px; color: rgba(255,255,255,0.30); font-family: 'JetBrains Mono', monospace; }

/* PAGE WRAP */
.pw { max-width: 1080px; margin: 0 auto; padding: 24px 20px 48px; }

/* PAGE HEADER */
.phdr {
    background: linear-gradient(120deg, var(--navy2) 0%, var(--navy) 100%);
    border-radius: var(--r);
    padding: 20px 26px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: var(--sh2);
}

.phdr-title { font-size: 18px; font-weight: 800; color: #fff; letter-spacing: -0.2px; }
.phdr-sub   { font-size: 12px; color: rgba(255,255,255,0.50); margin-top: 3px; }

.phdr-badge {
    background: rgba(212,160,23,0.20);
    border: 1px solid rgba(212,160,23,0.40);
    color: #FCD34D;
    font-size: 10.5px;
    font-weight: 700;
    padding: 5px 13px;
    border-radius: 20px;
    letter-spacing: 0.6px;
    text-transform: uppercase;
    white-space: nowrap;
}

/* STEP PROGRESS */
.step-wrap {
    background: var(--card);
    border: 1px solid var(--bdr);
    border-radius: var(--r);
    padding: 14px 22px;
    margin-bottom: 18px;
    box-shadow: var(--sh);
}

.step-row { display: flex; align-items: center; gap: 0; }

.step-item { display: flex; align-items: center; flex: 1; gap: 8px; position: relative; }

.step-item:not(:last-child)::after {
    content: '';
    position: absolute;
    left: 28px; top: 50%;
    transform: translateY(-50%);
    width: calc(100% - 28px);
    height: 2px;
    background: var(--bdr);
    z-index: 0;
}

.step-item.done::after  { background: var(--navy); }
.step-item.active::after { background: linear-gradient(90deg,var(--navy),var(--bdr)); }

.s-num {
    width: 28px; height: 28px;
    border-radius: 50%;
    font-size: 11.5px; font-weight: 700;
    display: flex; align-items: center; justify-content: center;
    flex-shrink: 0; position: relative; z-index: 1;
}

.s-num.done   { background: var(--navy); color: #fff; }
.s-num.active { background: var(--gold); color: var(--navy2); }
.s-num.todo   { background: #EFF2F7; color: var(--light); border: 1.5px solid var(--bdr); }

.s-lbl { font-size: 12px; font-weight: 600; white-space: nowrap; }
.s-lbl.done   { color: var(--navy); }
.s-lbl.active { color: var(--navy); }
.s-lbl.todo   { color: var(--light); }

.prog-bar { height: 3px; background: var(--bdr); border-radius: 2px; margin-bottom: 14px; overflow: hidden; }
.prog-fill { height: 100%; background: linear-gradient(90deg, var(--navy2), var(--gold)); border-radius: 2px; transition: width 0.3s; }

/* CARDS */
.card {
    background: var(--card);
    border: 1px solid var(--bdr);
    border-radius: var(--r);
    padding: 20px 22px;
    margin-bottom: 16px;
    box-shadow: var(--sh);
}

.card-hdr {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 16px; padding-bottom: 12px;
    border-bottom: 1px solid var(--bdr);
}

.card-title {
    font-size: 15px; font-weight: 700; color: var(--navy);
    display: flex; align-items: center; gap: 9px;
    letter-spacing: -0.1px;
}

.card-pip { width: 3px; height: 18px; background: var(--gold); border-radius: 2px; flex-shrink: 0; }
.card-sub { font-size: 11.5px; color: var(--muted); }

/* SECTION LABEL */
.slabel {
    font-size: 10.5px; font-weight: 700; color: var(--muted);
    letter-spacing: 0.9px; text-transform: uppercase;
    margin-bottom: 11px; padding-bottom: 7px;
    border-bottom: 1px solid var(--bdr);
}

/* KPI GRID */
.kgrid { display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 12px; }
@media(max-width:900px) { .kgrid { grid-template-columns: repeat(2,1fr); } }

.kcard {
    background: var(--card); border: 1px solid var(--bdr);
    border-radius: var(--r); padding: 16px 18px 13px;
    box-shadow: var(--sh); position: relative; overflow: hidden;
}

.kcard::after {
    content: ''; position: absolute; bottom: 0; left: 0; right: 0;
    height: 3px; background: linear-gradient(90deg, var(--navy), var(--gold));
}

.k-lbl { font-size: 10px; font-weight: 700; color: var(--muted); letter-spacing: 0.9px; text-transform: uppercase; margin-bottom: 8px; }
.k-val { font-family: 'JetBrains Mono', monospace; font-size: 26px; font-weight: 500; color: var(--navy); letter-spacing: -1px; line-height: 1; }
.k-tag { font-size: 11px; color: var(--muted); margin-top: 6px; }

/* FLAGS */
.flist { display: flex; flex-direction: column; gap: 7px; }

.fitem {
    display: flex; align-items: flex-start; gap: 11px;
    padding: 10px 14px; border-radius: 7px; border: 1px solid; font-size: 13px;
}

.fitem.cr { background: var(--rbg); border-color: #FECACA; color: var(--red); }
.fitem.hi { background: var(--obg); border-color: #FED7AA; color: var(--org); }
.fitem.md { background: var(--abg); border-color: #FDE68A; color: var(--amb); }

.fbadge {
    font-size: 9.5px; font-weight: 700; letter-spacing: 0.7px; text-transform: uppercase;
    padding: 2px 7px; border-radius: 3px; flex-shrink: 0; margin-top: 1px;
}

.fitem.cr .fbadge { background: var(--red);  color: #fff; }
.fitem.hi .fbadge { background: var(--org);  color: #fff; }
.fitem.md .fbadge { background: var(--amb);  color: #fff; }
.fbody { flex: 1; line-height: 1.45; }
.fmeta { font-family: 'JetBrains Mono', monospace; font-size: 10.5px; opacity: 0.55; margin-top: 3px; }

/* AUTO REJECT */
.ar-banner {
    background: var(--rbg); border: 1.5px solid #FECACA;
    border-left: 4px solid var(--red); border-radius: var(--r);
    padding: 13px 18px; margin-bottom: 16px;
    color: var(--red); font-weight: 700; font-size: 14px;
}

/* INPUTS */
.stTextInput input, .stNumberInput input {
    background: var(--bg) !important;
    border: 1.5px solid var(--bdr2) !important;
    border-radius: var(--r2) !important;
    color: var(--text) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
    padding: 8px 11px !important;
    transition: border-color 0.15s, box-shadow 0.15s !important;
}

.stTextInput input:focus, .stNumberInput input:focus {
    border-color: var(--blue) !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,0.10) !important;
    background: #fff !important;
    outline: none !important;
}

.stSelectbox > div > div {
    background: var(--bg) !important;
    border: 1.5px solid var(--bdr2) !important;
    border-radius: var(--r2) !important;
    color: var(--text) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
}

label {
    color: var(--mid) !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    font-family: 'Inter', sans-serif !important;
    margin-bottom: 4px !important;
}

/* BUTTONS */
.stButton > button {
    background: var(--navy) !important;
    color: #fff !important;
    border: none !important;
    border-radius: var(--r2) !important;
    font-weight: 600 !important;
    font-size: 13.5px !important;
    font-family: 'Inter', sans-serif !important;
    padding: 9px 20px !important;
    box-shadow: var(--sh) !important;
    transition: background 0.15s, transform 0.1s !important;
    white-space: nowrap !important;
}

.stButton > button:hover   { background: var(--navy2) !important; }
.stButton > button:active  { transform: scale(0.98) !important; }

.stDownloadButton > button {
    background: #fff !important;
    border: 1.5px solid var(--bdr2) !important;
    color: var(--navy) !important;
    border-radius: var(--r2) !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    font-family: 'Inter', sans-serif !important;
    padding: 9px 18px !important;
    transition: all 0.15s !important;
}

.stDownloadButton > button:hover {
    background: var(--navy) !important;
    color: #fff !important;
    border-color: var(--navy) !important;
}

/* TABLES */
.stDataFrame { border: 1px solid var(--bdr) !important; border-radius: var(--r) !important; overflow: hidden !important; box-shadow: var(--sh) !important; }

/* METRICS */
.stMetric { background: #fff !important; border: 1px solid var(--bdr) !important; border-radius: var(--r) !important; padding: 13px !important; box-shadow: var(--sh) !important; }
[data-testid="stMetricLabel"] { font-size: 10.5px !important; font-weight: 700 !important; color: var(--muted) !important; text-transform: uppercase !important; letter-spacing: 0.8px !important; }
[data-testid="stMetricValue"] { font-family: 'JetBrains Mono', monospace !important; font-size: 20px !important; color: var(--navy) !important; font-weight: 500 !important; }

div[data-testid="stExpander"] { background: var(--bg) !important; border: 1px solid var(--bdr) !important; border-radius: var(--r) !important; }
div[data-testid="stExpander"] summary { font-weight: 600 !important; color: var(--navy) !important; font-size: 13.5px !important; }
[data-testid="stFileUploader"] { border: 2px dashed var(--bdr2) !important; border-radius: var(--r) !important; background: #F8FAFC !important; }
.stCaption  { color: var(--muted) !important; font-size: 11.5px !important; }
.stSuccess, .stInfo, .stWarning, .stError { border-radius: var(--r) !important; font-size: 13.5px !important; }

/* NAV BUTTON ROW — compact, not full width */
.nav-btn-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-top: 20px;
    padding-top: 16px;
    border-top: 1px solid var(--bdr);
}

/* Override streamlit full-width for nav buttons only */
.nav-btn-wrap .stButton { display: inline-block !important; }
.nav-btn-wrap .stButton > button {
    min-width: 160px !important;
    max-width: 220px !important;
    width: auto !important;
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

SECTORS    = list(SECTOR_CATEGORY_WEIGHTS.keys())
STEPS      = ["Application", "Financial Metrics", "Banking & Credit", "Business Health", "Advanced Risk"]
STEP_COUNT = len(STEPS)

for _k, _v in [
    ("results", None), ("breakdown", None), ("red_flags", None),
    ("input_data", {}), ("step", 0), ("page", "Score Calculator"),
]:
    if _k not in st.session_state:
        st.session_state[_k] = _v


@st.cache_resource
def load_artifacts():
    mp = MODELS_DIR / "ahp_prediction_model.pkl"
    ip = MODELS_DIR / "ahp_imputer.pkl"
    fp = MODELS_DIR / "ahp_features.pkl"
    if not (mp.exists() and ip.exists() and fp.exists()):
        return None, None, None, "Model artifacts not found. Run `python train.py` and refresh."
    return joblib.load(mp), joblib.load(ip), joblib.load(fp), None


def read_metrics() -> Optional[dict]:
    for p in [MODELS_DIR / "model_metrics.json", MODELS_DIR / "train_meta.json"]:
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
    return None


def to_excel_bytes(dfs: Dict[str, pd.DataFrame]) -> bytes:
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        for name, df in dfs.items():
            if df is not None and not df.empty:
                df.to_excel(w, sheet_name=name[:31], index=False)
    return buf.getvalue()


def _map_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    for col, mapping in categorical_mappings.items():
        c = normalize_colname(col)
        if c in df.columns:
            df[c] = df[c].map(lambda v, m=mapping: m.get(v, 3) if isinstance(v, str) else v)
    return df


def score_breakdown(row: pd.Series, sector: str = "general") -> Dict[str, Any]:
    set_sector(sector)
    breakdown: Dict[str, Any] = {}
    cat_weights = SECTOR_CATEGORY_WEIGHTS.get(sector, SECTOR_CATEGORY_WEIGHTS["general"])
    for category, cat_w in cat_weights.items():
        cat_score = 0.0; used_w = 0.0; mrows = []
        for metric in category_metrics.get(category, []):
            m        = normalize_colname(metric)
            criteria = column_to_criteria_key.get(m, m)
            w        = float(submetric_weights.get(category, {}).get(criteria, 0.0))
            if w == 0: continue
            s = float(score_metric(m, row.get(m, np.nan)))
            cat_score += s * w; used_w += w
            mrows.append({"Metric": criteria, "Value": row.get(m, np.nan), "Score(1-5)": s, "Weight": w})
        normalized = (cat_score / used_w) if used_w > 0 else 3.0
        breakdown[category] = {
            "CategoryScore": float(normalized), "CategoryWeight": float(cat_w),
            "WeightedContribution": float(normalized * cat_w), "Metrics": mrows,
        }
    return breakdown


def predict_company(
    input_dict: Dict[str, Any], model, imputer, feature_cols: List[str], sector: str = "general",
) -> Tuple[float, float, float, str, str, str, Dict[str, Any], List[Dict[str, Any]], bool, str]:
    set_sector(sector)
    clean = {normalize_colname(k): v for k, v in (input_dict or {}).items()}
    df    = pd.DataFrame([clean])
    ahp   = float(compute_ahp_score(df.iloc[0]))
    df    = _map_categoricals(df)
    for col in feature_cols:
        if col not in df.columns: df[col] = np.nan
    X     = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    X_imp = imputer.transform(X)
    ml    = float(model.predict(X_imp)[0])
    hybrid = 0.60 * ahp + 0.40 * ml
    flags  = detect_red_flags(df.iloc[0])
    auto_rej, reject_reason = is_auto_reject(df.iloc[0])
    if auto_rej:
        grade, decision, risk = "D", "REJECT", "VERY HIGH RISK"
    else:
        grade, decision, risk = grade_from_score(hybrid)
    breakdown = score_breakdown(df.iloc[0], sector)
    LOG.info("Sector=%s AHP=%.3f ML=%.3f Hybrid=%.3f Grade=%s", sector, ahp, ml, hybrid, grade)
    return ml, ahp, hybrid, grade, decision, risk, breakdown, flags, auto_rej, reject_reason


def build_pdf(company: str, inputs: dict, scores: dict, breakdown: dict,
              flags: List[dict], metrics: Optional[dict] = None) -> bytes:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except Exception as e:
        raise RuntimeError("pip install reportlab") from e

    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.6*cm, rightMargin=1.6*cm,
                            topMargin=2.4*cm, bottomMargin=1.6*cm)
    ss  = getSampleStyleSheet()
    ts_ = datetime.now().strftime("%Y-%m-%d %H:%M")
    NV  = "#1A3A6B"; GD = "#D4A017"

    H1   = ParagraphStyle("H1",   parent=ss["Heading1"], fontSize=16, textColor=colors.HexColor(NV))
    H2   = ParagraphStyle("H2",   parent=ss["Heading2"], fontSize=12, textColor=colors.HexColor(NV))
    BODY = ParagraphStyle("BODY", parent=ss["BodyText"],  fontSize=9,  leading=13)

    def _hf(c, d):
        c.saveState(); w, h = A4
        c.setFillColor(colors.HexColor(NV)); c.rect(0, h-50, w, 50, fill=1, stroke=0)
        c.setFillColor(colors.HexColor(GD)); c.rect(0, h-53, w, 3,  fill=1, stroke=0)
        c.setFillColor(colors.white); c.setFont("Helvetica-Bold", 11)
        c.drawString(1.6*cm, h-31, "MSME Credit Scorecard — Confidential")
        c.setFont("Helvetica", 8); c.drawRightString(w-1.6*cm, h-20, f"Generated: {ts_}")
        c.setFillColor(colors.HexColor("#888")); c.drawRightString(w-1.6*cm, 0.9*cm, f"Page {d.page}")
        c.restoreState()

    def _tbl(data, widths):
        t = Table(data, colWidths=widths)
        t.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(-1,0), colors.HexColor(NV)),
            ("TEXTCOLOR",     (0,0),(-1,0), colors.white),
            ("FONTNAME",      (0,0),(-1,0), "Helvetica-Bold"),
            ("GRID",          (0,0),(-1,-1), 0.4, colors.HexColor("#E2E8F0")),
            ("ROWBACKGROUNDS",(0,1),(-1,-1), [colors.white, colors.HexColor("#F5F7FA")]),
            ("FONTSIZE",      (0,0),(-1,-1), 9), ("VALIGN", (0,0),(-1,-1), "MIDDLE"),
            ("LEFTPADDING",   (0,0),(-1,-1), 10), ("TOPPADDING", (0,0),(-1,-1), 7),
            ("BOTTOMPADDING", (0,0),(-1,-1), 7),
        ]))
        return t

    s = [Spacer(1,8), Paragraph("Executive Summary", H1), Spacer(1,8)]
    s += [Paragraph(f"Company: <b>{(company or '').strip() or 'NA'}</b>", BODY),
          Paragraph(f"Sector: <b>{scores.get('sector','General').title()}</b>", BODY),
          Paragraph(f"Date: <b>{ts_}</b>", BODY), Spacer(1,10)]
    s.append(_tbl([
        ["Final Score (0–5)", f"{scores['hybrid']:.3f}"],
        ["Grade",             scores["grade"]],
        ["Decision",          scores["decision"]],
        ["Risk Band",         scores["risk"]],
        ["AHP Score",         f"{scores['ahp']:.3f}"],
        ["ML Score",          f"{scores['ml']:.3f}"],
        ["Sector",            scores.get("sector","General").title()],
        ["Auto-Reject",       "YES" if scores.get("auto_reject") else "NO"],
    ], [7.5*cm, 8.5*cm]))
    s.append(Spacer(1,12))

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.2))
        axes[0].bar(["AHP","ML","Hybrid"], [scores["ahp"],scores["ml"],scores["hybrid"]],
                    color=[NV,"#2563EB",GD], alpha=0.88, width=0.5)
        axes[0].set_title("Method Comparison", fontweight="bold"); axes[0].set_ylim(0,5)
        axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)
        cn = [k for k in breakdown if k != "TotalScore"]
        axes[1].barh(cn, [breakdown[k]["WeightedContribution"] for k in cn], color=NV, alpha=0.85)
        axes[1].set_title("Category Contributions", fontweight="bold")
        axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)
        bi = BytesIO(); fig.tight_layout(); fig.savefig(bi, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig); bi.seek(0); s.append(Image(bi, width=16*cm, height=5*cm))
    except Exception as e:
        s.append(Paragraph(f"Charts unavailable: {e}", BODY))

    s.append(PageBreak())
    s += [Paragraph("Risk Analysis", H1), Spacer(1,8)]
    if flags:
        s += [Paragraph("Red Flag Triggers", H2), Spacer(1,5)]
        fr = [["Severity","Trigger","Message","Value"]]
        for f in flags: fr.append([f["severity"],f["trigger"],f["message"][:55],f["value"]])
        s.append(_tbl(fr, [2.2*cm,3*cm,9*cm,2.3*cm])); s.append(Spacer(1,10))

    s += [Paragraph("Category Breakdown", H2), Spacer(1,5)]
    cr = [["Category","Score","Weight","Contribution"]]
    for cat, v in breakdown.items():
        if cat == "TotalScore": continue
        cr.append([cat,f"{v['CategoryScore']:.2f}",f"{v['CategoryWeight']:.0%}",f"{v['WeightedContribution']:.3f}"])
    s.append(_tbl(cr, [7.5*cm,2.5*cm,2.5*cm,4*cm])); s.append(Spacer(1,10))

    s += [Paragraph("Metric Scores", H2), Spacer(1,5)]
    for cat, v in breakdown.items():
        if cat == "TotalScore": continue
        md = [["Metric","Value","Score","Weight"]] + [
            [m["Metric"], str(round(m["Value"],2) if isinstance(m["Value"],float) else m["Value"]),
             f"{m['Score(1-5)']:.1f}", f"{m['Weight']:.3f}"] for m in v.get("Metrics",[])]
        if len(md) > 1:
            s.append(Paragraph(f"<b>{cat}</b>", BODY))
            s.append(_tbl(md, [5.5*cm,3*cm,3*cm,2*cm])); s.append(Spacer(1,7))

    s.append(PageBreak())
    if metrics:
        s += [Paragraph("Model Statistics", H1), Spacer(1,8)]
        s.append(_tbl([["Metric","Value"],
            ["Model",  metrics.get("model","NA")],
            ["R²",     str(round(float(metrics.get("r2",0) or 0),4))],
            ["MAE",    str(round(float(metrics.get("mae",0) or 0),4))],
            ["RMSE",   str(round(float(metrics.get("rmse",0) or 0),4))],
            ["MAPE%",  str(round(float(metrics.get("mape",0) or 0),2))],
            ["CV R²",  f"{metrics.get('cv_mean','NA')} ± {metrics.get('cv_std','NA')}"],
            ["N Rows", str(metrics.get("n_rows","NA"))],
        ], [6*cm,10.5*cm])); s.append(Spacer(1,12))

    s += [Paragraph("Input Data Snapshot", H1), Spacer(1,8)]
    s.append(_tbl([["Field","Value"]]+[[str(k),"" if v is None else str(v)] for k,v in inputs.items()],
                  [7*cm,9.5*cm]))
    doc.build(s, onFirstPage=_hf, onLaterPages=_hf)
    return buf.getvalue()


def _topnav() -> None:
    st.markdown(
        f'<div class="topnav">'
        f'<div class="nav-left">'
        f'<div class="nav-icon">🏦</div>'
        f'<div><div class="nav-name">MSME Credit Scorecard</div>'
        f'<div class="nav-tag">Credit Assessment & Risk Management</div></div>'
        f'</div>'
        f'<div class="nav-date">{datetime.now().strftime("%d %b %Y")}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    pg = st.session_state.page
    with c1:
        if st.button("📊 Score Calculator", use_container_width=True,
                     type="primary" if pg == "Score Calculator" else "secondary"):
            st.session_state.page = "Score Calculator"
            st.session_state.step = 0; st.rerun()
    with c2:
        if st.button("📁 Batch Processing", use_container_width=True,
                     type="primary" if pg == "Batch Processing" else "secondary"):
            st.session_state.page = "Batch Processing"; st.rerun()
    with c3:
        if st.button("📈 Model Statistics", use_container_width=True,
                     type="primary" if pg == "Model Statistics" else "secondary"):
            st.session_state.page = "Model Statistics"; st.rerun()
    st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)


def _phdr(title: str, sub: str, badge: str = "") -> None:
    b = f'<span class="phdr-badge">{badge}</span>' if badge else ""
    st.markdown(
        f'<div class="phdr">'
        f'<div><div class="phdr-title">{title}</div><div class="phdr-sub">{sub}</div></div>'
        f'{b}</div>',
        unsafe_allow_html=True,
    )


def _step_bar(cur: int) -> None:
    pct = int((cur / (STEP_COUNT - 1)) * 100) if STEP_COUNT > 1 else 0
    items = ""
    for i, lbl in enumerate(STEPS):
        if i < cur:   cls = "done"
        elif i == cur: cls = "active"
        else:          cls = "todo"
        num = "✓" if i < cur else str(i + 1)
        items += (
            f'<div class="step-item {cls}">'
            f'<div class="s-num {cls}">{num}</div>'
            f'<span class="s-lbl {cls}">{lbl}</span>'
            f'</div>'
        )
    st.markdown(
        f'<div class="step-wrap">'
        f'<div class="prog-bar"><div class="prog-fill" style="width:{pct}%"></div></div>'
        f'<div class="step-row">{items}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _card(title: str = "", sub: str = "") -> None:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    if title:
        s = f'<span class="card-sub">{sub}</span>' if sub else ""
        st.markdown(
            f'<div class="card-hdr">'
            f'<div class="card-title"><div class="card-pip"></div>{title}</div>'
            f'{s}</div>',
            unsafe_allow_html=True,
        )


def _end() -> None:
    st.markdown('</div>', unsafe_allow_html=True)


def _num(label: str, key: str, mn: Optional[float] = None, mx: Optional[float] = None) -> float:
    stored = st.session_state.get(key, None)
    val    = float(stored) if stored is not None else None
    result = st.number_input(
        label, key=key,
        value=val,
        min_value=mn, max_value=mx, step=0.01, format="%.2f",
    )
    return float(result) if result is not None else 0.0


def _kpi(items: List[Tuple[str, str, str]]) -> None:
    cards = "".join(
        f'<div class="kcard"><div class="k-lbl">{l}</div>'
        f'<div class="k-val">{v}</div><div class="k-tag">{t}</div></div>'
        for l, v, t in items
    )
    st.markdown(f'<div class="kgrid">{cards}</div>', unsafe_allow_html=True)


def _flags(flags: List[Dict]) -> None:
    if not flags:
        st.success("✅ No red flags detected — application is within acceptable risk parameters")
        return
    sc = {"CRITICAL": "cr", "HIGH": "hi", "MEDIUM": "md"}
    ic = {"CRITICAL": "⛔", "HIGH": "⚠️", "MEDIUM": "⚡"}
    st.markdown('<div class="flist">', unsafe_allow_html=True)
    for f in flags:
        cls = sc.get(f["severity"], "md")
        st.markdown(
            f'<div class="fitem {cls}">'
            f'<span class="fbadge">{f["severity"]}</span>'
            f'<div class="fbody">{ic.get(f["severity"],"•")} {f["message"]}'
            f'<div class="fmeta">{f["column"]} = {f["value"]}</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)


def _nav_btns(prev_label: Optional[str], prev_step: Optional[int],
              next_label: Optional[str], next_step: Optional[int],
              submit: bool = False, model=None, imputer=None, features=None) -> None:
    left_col, _, right_col = st.columns([1, 2, 1])
    with left_col:
        if prev_label and prev_step is not None:
            if st.button(f"← {prev_label}"):
                st.session_state.step = prev_step; st.rerun()
    with right_col:
        if submit:
            if st.button(f"🔍 Generate Assessment", type="primary", use_container_width=True):
                _run_scoring(model, imputer, features)
        elif next_label and next_step is not None:
            if st.button(f"{next_label} →", type="primary", use_container_width=True):
                st.session_state.step = next_step; st.rerun()


def _collect() -> Dict[str, Any]:
    return {
        "company name":            st.session_state.get("company_name", ""),
        "revenue growth":          st.session_state.get("revenue_growth") or 0.0,
        "ebitda margin":           st.session_state.get("ebitda_margin") or 0.0,
        "ebit margin":             st.session_state.get("ebit_margin") or 0.0,
        "roe":                     st.session_state.get("roe") or 0.0,
        "roce":                    st.session_state.get("roce") or 0.0,
        "dso":                     st.session_state.get("dso") or 0.0,
        "receivable turnover":     st.session_state.get("receivables_turnover") or 0.0,
        "quick ratio":             st.session_state.get("quick_ratio") or 0.0,
        "current ratio":           st.session_state.get("current_ratio") or 0.0,
        "d/e ratio":               st.session_state.get("de_ratio") or 0.0,
        "interest coverage ratio": st.session_state.get("interest_coverage") or 0.0,
        "dsr":                     st.session_state.get("dsr") or 0.0,
        "business vintage":        st.session_state.get("business_vintage") or 0.0,
        "altman z score":          st.session_state.get("altman_z") or 0.0,
        "customer profile":        st.session_state.get("customer_profile", "Mixed Clients"),
        "industry outlook":        st.session_state.get("industry_outlook", "Stable"),
        "compliance risk":         st.session_state.get("compliance_risk", "Average"),
        "gst q1":                  st.session_state.get("gst_q1") or 0.0,
        "gst q2":                  st.session_state.get("gst_q2") or 0.0,
        "gst q3":                  st.session_state.get("gst_q3") or 0.0,
        "gst q4":                  st.session_state.get("gst_q4") or 0.0,
        "customer concentration":  st.session_state.get("customer_concentration") or 0.0,
        "supplier concentration":  st.session_state.get("supplier_concentration") or 0.0,
    }


def _run_scoring(model, imputer, features: List[str]) -> None:
    input_data = _collect()
    try:
        ml, ahp, hybrid, grade, decision, risk, bd, flags, auto_rej, rej_reason = predict_company(
            input_data, model, imputer, features,
            sector=st.session_state.get("sector_select", "general"),
        )
        st.session_state.results = {
            "ml": ml, "ahp": ahp, "hybrid": hybrid,
            "grade": grade, "decision": decision, "risk": risk,
            "sector": st.session_state.get("sector_select", "general"),
            "auto_reject": auto_rej, "reject_reason": rej_reason,
        }
        st.session_state.breakdown  = bd
        st.session_state.red_flags  = flags
        st.session_state.input_data = input_data
        st.rerun()
    except Exception as e:
        LOG.exception("Scoring failed")
        st.error(f"Assessment failed: {e}")


def _step0() -> None:
    _card("Application Details", "Enter company identity and select industry sector")
    c1, c2 = st.columns([3, 1])
    with c1:
        st.text_input("Company Name", key="company_name",
                      value=str(st.session_state.get("company_name", "") or ""),
                      placeholder="Enter registered company name")
    with c2:
        st.selectbox("Industry Sector", SECTORS,
                     index=SECTORS.index("general"), key="sector_select")
    _end()
    _nav_btns(None, None, "Financial Metrics", 1)


def _step1() -> None:
    _card("Financial Metrics", "Revenue, profitability and operational efficiency ratios")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="slabel">Profitability</div>', unsafe_allow_html=True)
        _num("Revenue Growth (%)",   "revenue_growth")
        _num("EBITDA Margin (%)",    "ebitda_margin")
        _num("EBIT Margin (%)",      "ebit_margin")
    with c2:
        st.markdown('<div class="slabel">Returns</div>', unsafe_allow_html=True)
        _num("Return on Equity (%)", "roe")
        _num("Return on Capital (%)", "roce")
    with c3:
        st.markdown('<div class="slabel">Efficiency</div>', unsafe_allow_html=True)
        _num("Days Sales Outstanding", "dso",                  mn=0.0)
        _num("Receivables Turnover",   "receivables_turnover",  mn=0.0)
    _end()
    _nav_btns("Application", 0, "Banking & Credit", 2)


def _step2() -> None:
    _card("Banking & Creditworthiness", "Liquidity, leverage and debt service capacity")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="slabel">Liquidity</div>', unsafe_allow_html=True)
        _num("Quick Ratio",   "quick_ratio",   mn=0.0)
        _num("Current Ratio", "current_ratio", mn=0.0)
    with c2:
        st.markdown('<div class="slabel">Leverage</div>', unsafe_allow_html=True)
        _num("Debt / Equity Ratio",     "de_ratio",         mn=0.0)
        _num("Interest Coverage Ratio", "interest_coverage")
    with c3:
        st.markdown('<div class="slabel">Debt Service</div>', unsafe_allow_html=True)
        _num("Debt Service Ratio", "dsr", mn=0.0)
    _end()
    _nav_btns("Financial Metrics", 1, "Business Health", 3)


def _step3() -> None:
    _card("Business Health", "Operational history and qualitative risk factors")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="slabel">Quantitative</div>', unsafe_allow_html=True)
        _num("Business Vintage (Years)", "business_vintage", mn=0.0)
        _num("Altman Z-Score",           "altman_z")
    with c2:
        st.markdown('<div class="slabel">Qualitative</div>', unsafe_allow_html=True)
        st.selectbox("Customer Profile",
            ["Large Clients","Mid-Sized Clients","Mixed Clients","Small Clients","Unstable Clients"],
            key="customer_profile")
        st.selectbox("Industry Outlook",
            ["Strong Growth","Moderate Growth","Stable","Declining","Severe Decline"],
            key="industry_outlook")
    _end()
    _nav_btns("Banking & Credit", 2, "Advanced Risk", 4)


def _step4(model, imputer, features: List[str]) -> None:
    _card("Advanced Risk Indicators", "GST compliance, concentration risk and bankruptcy triggers")
    st.selectbox("Compliance Risk Rating",
        ["Clean","Good","Average","Poor","High Risk"], key="compliance_risk")

    st.markdown('<div class="slabel" style="margin-top:14px">GST Filing History</div>',
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        _num("GST Q1 (Apr – Jun)", "gst_q1", mn=0.0)
        _num("GST Q2 (Jul – Sep)", "gst_q2", mn=0.0)
    with c2:
        _num("GST Q3 (Oct – Dec)", "gst_q3", mn=0.0)
        _num("GST Q4 (Jan – Mar)", "gst_q4", mn=0.0)

    st.markdown('<div class="slabel" style="margin-top:14px">Concentration Risk</div>',
                unsafe_allow_html=True)
    c3, c4 = st.columns(2)
    with c3:
        _num("Customer Concentration (%)", "customer_concentration", mn=0.0, mx=100.0)
    with c4:
        _num("Supplier Concentration (%)", "supplier_concentration", mn=0.0, mx=100.0)
    _end()
    _nav_btns("Business Health", 3, None, None, submit=True, model=model, imputer=imputer, features=features)


def _show_results() -> None:
    results   = st.session_state.results
    breakdown = st.session_state.breakdown
    flags     = st.session_state.red_flags or []
    idata     = st.session_state.input_data
    company   = idata.get("company name", "—") or "—"
    sector    = results.get("sector", "general").title()

    _phdr(
        f"Assessment Result — {company}",
        f"Sector: {sector}  ·  Generated {datetime.now().strftime('%d %b %Y, %H:%M')}",
        results["decision"],
    )

    if results.get("auto_reject"):
        st.markdown(
            f'<div class="ar-banner">⛔ AUTO-REJECT TRIGGERED — {results.get("reject_reason","")}</div>',
            unsafe_allow_html=True,
        )

    _card("Score Summary", "60% AHP + 40% Machine Learning hybrid model")
    _kpi([
        ("Final Score (0–5)", f"{results['hybrid']:.3f}", "Hybrid weighted"),
        ("Credit Grade",       results["grade"],           "Policy grade band"),
        ("Decision",           results["decision"],        "Credit recommendation"),
        ("Risk Classification", results["risk"],           f"Sector: {sector}"),
    ])
    _end()

    _card("Method Comparison", "AHP rule-based vs ML prediction vs Hybrid")
    c1, c2 = st.columns([3, 1])
    with c1:
        st.dataframe(pd.DataFrame({
            "Method":   ["AHP (Rule-Based)", "ML Model (XGBoost)", "Hybrid Weighted"],
            "Score":    [results["ahp"], results["ml"], results["hybrid"]],
            "Grade":    [grade_from_score(results["ahp"])[0],
                         grade_from_score(results["ml"])[0], results["grade"]],
            "Decision": [grade_from_score(results["ahp"])[1],
                         grade_from_score(results["ml"])[1], results["decision"]],
        }), hide_index=True, use_container_width=True)
    with c2:
        st.metric("AHP Score",    f"{results['ahp']:.3f}")
        st.metric("ML Score",     f"{results['ml']:.3f}")
        st.metric("Hybrid Score", f"{results['hybrid']:.3f}")
    _end()

    _card("Category Breakdown", f"Sector-weighted scores — {sector}")
    cat_df = pd.DataFrame([
        {"Category": k, "Score (1–5)": round(v["CategoryScore"],3),
         "Weight": f"{v['CategoryWeight']:.0%}", "Contribution": round(v["WeightedContribution"],4)}
        for k, v in breakdown.items()
    ])
    st.dataframe(cat_df, hide_index=True, use_container_width=True)
    with st.expander("View detailed metric scores"):
        for cat, v in breakdown.items():
            st.markdown(f"**{cat}** — `{v['CategoryScore']:.3f}`")
            mdf = pd.DataFrame(v.get("Metrics", []))
            if not mdf.empty:
                st.dataframe(mdf, hide_index=True, use_container_width=True)
            st.markdown("---")
    _end()

    _card("Risk Triggers & Red Flags", "High-risk and bankruptcy early warning indicators")
    _flags(flags)
    _end()

    st.info(f"📌 {get_risk_interpretation(results['hybrid'])}")

    _card("Export Report")
    result_df = pd.DataFrame([{
        "Company": idata.get("company name",""), "Sector": results.get("sector",""),
        "Final Score": results["hybrid"], "Grade": results["grade"],
        "Decision": results["decision"], "Risk Band": results["risk"],
        "AHP Score": results["ahp"], "ML Score": results["ml"],
        "Auto_Reject": results.get("auto_reject", False), **idata,
    }])
    flags_df    = pd.DataFrame(flags) if flags else pd.DataFrame()
    excel_bytes = to_excel_bytes({
        "Score_Result": result_df, "Red_Flags": flags_df,
        "Category_Breakdown": pd.DataFrame([
            {"Category": k, **{kk: vv for kk, vv in v.items() if kk != "Metrics"}}
            for k, v in breakdown.items()
        ]),
    })
    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button("📥 Export Excel", data=excel_bytes,
            file_name=f"credit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True)
    with c2:
        try:
            pdf = build_pdf(idata.get("company name",""), idata, results, breakdown, flags, read_metrics())
            st.download_button("📄 Export PDF", data=pdf,
                file_name=f"credit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf", use_container_width=True)
        except Exception as e:
            st.warning(f"PDF: {e}")
    with c3:
        if st.button("← New Assessment", use_container_width=True):
            for k in ["results","breakdown","red_flags","input_data"]:
                st.session_state[k] = None if k != "input_data" else {}
            st.session_state.step = 0; st.rerun()
    _end()


def page_score_calculator(model, imputer, features: List[str]) -> None:
    if st.session_state.results is not None:
        _show_results(); return

    _phdr("Credit Score Calculator",
          "Complete all 5 steps to generate a hybrid AHP + ML credit assessment",
          "AHP + ML Hybrid")
    step = st.session_state.step
    _step_bar(step)
    if   step == 0: _step0()
    elif step == 1: _step1()
    elif step == 2: _step2()
    elif step == 3: _step3()
    elif step == 4: _step4(model, imputer, features)


def batch_sector_detect(sheet_name: str) -> Optional[str]:
    n = sheet_name.lower()
    for sector, kws in {
        "manufacturing": ["manufacturing","factory","production","industrial"],
        "services":      ["services","service","consulting","logistics"],
        "trading":       ["trading","trade","wholesale","retail"],
        "healthcare":    ["health","hospital","pharma","medical"],
        "it":            ["it","software","technology","tech","digital"],
    }.items():
        if any(k in n for k in kws): return sector
    return None


def page_batch(model, imputer, features: List[str]) -> None:
    _phdr("Batch Credit Processing",
          "Upload an Excel workbook to score multiple companies across all requirements",
          "Multi-Sheet")

    _card("Upload & Configuration")
    sector_batch = st.selectbox("Default Sector", SECTORS,
                                index=SECTORS.index("general"), key="batch_sector")
    uploaded = st.file_uploader("Upload Excel workbook (.xlsx)", type=["xlsx"])
    _end()

    if not uploaded: return

    try:
        sheets = pd.read_excel(uploaded, sheet_name=None)
    except Exception as e:
        st.error(f"Cannot read file: {e}"); return

    st.success(f"✅ Loaded **{len(sheets)}** sheet(s): {', '.join(sheets.keys())}")

    if not st.button("Run Batch Assessment →", type="primary", use_container_width=True): return

    from common import (build_actual_vs_predicted, compute_model_statistics,
                        detect_red_flags, is_auto_reject)

    all_scores:  List[pd.DataFrame] = []
    all_avp:     List[pd.DataFrame] = []
    all_flags_l: List[Dict]         = []
    all_stats:   List[pd.DataFrame] = []
    all_bd:      List[Dict]         = []
    sheet_scores: Dict[str, pd.DataFrame] = {}

    with st.spinner("Processing all sheets…"):
        for sheet_name, raw_df in sheets.items():
            if raw_df is None or raw_df.empty: continue
            sector = batch_sector_detect(sheet_name) or sector_batch
            set_sector(sector)
            df = standardize_dataframe(raw_df)
            if df.empty: continue
            df = ensure_derived_metrics(df)
            df["AHP_Score"] = df.apply(lambda r: float(compute_ahp_score(r)), axis=1)
            df_ml = _map_categoricals(df.copy())
            for f in features:
                if f not in df_ml.columns: df_ml[f] = np.nan
            X     = df_ml[features].apply(pd.to_numeric, errors="coerce")
            X_imp = imputer.transform(X)
            df["ML_Score"]     = model.predict(X_imp).astype(float)
            df["Hybrid_Score"] = 0.60 * df["AHP_Score"] + 0.40 * df["ML_Score"]
            graded = df["Hybrid_Score"].apply(lambda s: grade_from_score(float(s)))
            df["Grade"]    = [g[0] for g in graded]
            df["Decision"] = [g[1] for g in graded]
            df["Risk_Band"]= [g[2] for g in graded]
            df["Sector"]   = sector
            ar = df.apply(lambda r: is_auto_reject(r)[0], axis=1)
            df.loc[ar, ["Decision","Grade","Risk_Band"]] = ["REJECT","D","REJECT"]
            df["Auto_Reject"] = ar
            try:
                nb = df_ml[features].apply(pd.to_numeric, errors="coerce")
                w  = {c: 1.0 for c in nb.columns}
                df["TOPSIS"] = topsis_score(nb, w).values if topsis_score else np.nan
                df["VIKOR"]  = vikor_score(nb, w).values  if vikor_score  else np.nan
            except Exception:
                df["TOPSIS"] = np.nan; df["VIKOR"] = np.nan
            base = [c for c in ["company name","Sector","AHP_Score","ML_Score","Hybrid_Score",
                    "Grade","Decision","Risk_Band","TOPSIS","VIKOR","Auto_Reject"] if c in df.columns]
            sc = df[base].sort_values("Hybrid_Score", ascending=False).reset_index(drop=True)
            sc.insert(0, "Rank", range(1, len(sc)+1)); sc.insert(0, "Source_Sheet", sheet_name)
            all_scores.append(sc); sheet_scores[sheet_name] = sc
            avp = build_actual_vs_predicted(df, model, imputer, features)
            avp.insert(0, "Source_Sheet", sheet_name); avp.insert(1, "Sector", sector)
            all_avp.append(avp)
            if "Actual_AHP" in avp.columns and "Predicted_ML" in avp.columns:
                s = compute_model_statistics(avp["Actual_AHP"].astype(float), avp["Predicted_ML"].astype(float))
                all_stats.append(pd.DataFrame([{
                    "Sheet": sheet_name, "Sector": sector, "N": s["n"],
                    "R2": round(s["r2"],4), "MAE": round(s["mae"],4), "RMSE": round(s["rmse"],4),
                    "MAPE_%": round(s["mape"],2),
                    "Rating": "EXCELLENT" if s["r2"]>0.8 else ("GOOD" if s["r2"]>0.6 else "FAIR"),
                }]))
            for _, row in df.iterrows():
                for flag in detect_red_flags(row):
                    flag["Company"] = row.get("company name","Unknown")
                    flag["Source_Sheet"] = sheet_name; all_flags_l.append(flag)
            from common import ahp_breakdown
            for _, row in df.iterrows():
                bd = ahp_breakdown(row)
                for cat, v in bd.items():
                    if cat == "TotalScore": continue
                    all_bd.append({"Sheet": sheet_name, "Company": row.get("company name","Unknown"),
                                   "Sector": sector, "Category": cat, "Score": v["CategoryScore"],
                                   "Weight": v["CategoryWeight"], "Contribution": v["Contribution"]})

    out: Dict[str, pd.DataFrame] = {}
    if all_scores:
        summary = pd.concat(all_scores, ignore_index=True).sort_values(
            "Hybrid_Score", ascending=False).reset_index(drop=True)
        summary.insert(0, "Overall_Rank", range(1, len(summary)+1))
        out["Summary_All"] = summary
        for sn, sc_df in sheet_scores.items(): out[f"Score_{sn[:24]}"] = sc_df
    if all_avp:    out["ActualVsPredicted"] = pd.concat(all_avp, ignore_index=True)
    if all_stats:  out["Model_Statistics"]  = pd.concat(all_stats, ignore_index=True)
    if all_flags_l:
        ff = pd.DataFrame(all_flags_l).sort_values(
            "severity", key=lambda s: s.map({"CRITICAL":4,"HIGH":3,"MEDIUM":2,"LOW":1}).fillna(0),
            ascending=False)
        out["Red_Flags"] = ff
    if all_bd: out["Category_Breakdown"] = pd.DataFrame(all_bd)
    excel_bytes = to_excel_bytes(out)

    if all_scores:
        merged = pd.concat(all_scores, ignore_index=True)
        total  = len(merged)
        gd     = merged["Grade"].value_counts().to_dict() if "Grade" in merged.columns else {}
        ac     = int(merged.get("Auto_Reject", pd.Series(dtype=bool)).sum())
        _card("Batch Results Summary")
        _kpi([
            ("Total Scored", str(total),                                  ""),
            ("Grade A",      str(gd.get("A",0)),                          "Approve"),
            ("Grade B",      str(gd.get("B",0)),                          "Approve"),
            ("Grade C/D",    str(gd.get("C",0)+gd.get("D",0)),           "Review / Reject"),
        ])
        if ac: st.error(f"⛔ {ac} companies triggered Auto-Reject conditions")
        if all_flags_l: st.warning(f"⚠️ {len(all_flags_l)} red flag triggers across all companies")
        _end()

    st.download_button("📥 Download Full Scorecard Workbook", data=excel_bytes,
        file_name=f"MSME_Scorecard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True)


def page_model_stats() -> None:
    _phdr("Model Statistics", "Statistical validation of the hybrid AHP + ML scoring model", "Req D")
    m = read_metrics()
    if not m:
        st.warning("No model metrics found. Run `python train.py` first."); return

    _card("Performance Metrics", "Accuracy on training + validation data")
    c1, c2, c3, c4 = st.columns(4)
    r2   = float(m.get("r2",   float("nan")) or 0)
    mae  = float(m.get("mae",  float("nan")) or 0)
    rmse = float(m.get("rmse", float("nan")) or 0)
    mape = float(m.get("mape", float("nan")) or 0)
    c1.metric("R² Score", f"{r2:.4f}",   delta="Excellent" if r2 > 0.8 else "Fair")
    c2.metric("MAE",      f"{mae:.4f}")
    c3.metric("RMSE",     f"{rmse:.4f}")
    c4.metric("MAPE",     f"{mape:.2f}%")
    _end()

    if "cv_mean" in m:
        _card("Cross-Validation", "5-Fold CV results")
        cv_mean = float(m.get("cv_mean",0) or 0); cv_std = float(m.get("cv_std",0) or 0)
        st.write(f"**Mean R²:** `{cv_mean:.4f}` ± `{cv_std:.4f}`")
        if isinstance(m.get("cv_scores"), list) and m["cv_scores"]:
            st.dataframe(pd.DataFrame({
                "Fold": [f"Fold {i+1}" for i in range(len(m["cv_scores"]))],
                "R²":   [round(float(s),4) for s in m["cv_scores"]],
            }), hide_index=True, use_container_width=True)
        _end()

    if m.get("red_flags") is not None:
        _card("Risk Summary from Training")
        col1, col2 = st.columns(2)
        col1.metric("Companies with Red Flags", str(m.get("red_flags",0)))
        col2.metric("Auto-Rejected (Training)", str(m.get("auto_rejects",0)))
        _end()

    avp_path = MODELS_DIR / "actual_vs_predicted.csv"
    if avp_path.exists():
        _card("Actual vs Predicted", "Training set comparison")
        avp = pd.read_csv(avp_path)
        st.dataframe(avp, hide_index=True, use_container_width=True)
        st.download_button("Download CSV", data=avp.to_csv(index=False),
                           file_name="actual_vs_predicted.csv", mime="text/csv")
        _end()

    if "features" in m:
        with st.expander(f"Features used ({m.get('n_features', len(m['features']))} total)"):
            st.write(", ".join(m["features"]))

    _card("Sector-Wise Category Weights", "Industry-specific weight distribution per sector")
    rows = [{"Sector": sector, **cat_w} for sector, cat_w in SECTOR_CATEGORY_WEIGHTS.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    _end()


def main() -> None:
    model, imputer, features, err = load_artifacts()
    _topnav()
    st.markdown('<div class="pw">', unsafe_allow_html=True)
    if err:
        st.error(err)
    else:
        page = st.session_state.page
        if page == "Score Calculator":
            page_score_calculator(model, imputer, features)
        elif page == "Batch Processing":
            page_batch(model, imputer, features)
        else:
            page_model_stats()
    st.markdown('</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()