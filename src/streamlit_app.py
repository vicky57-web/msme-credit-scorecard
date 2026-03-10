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
    --navy:   #1A3A6B; --navy2:  #0F2550; --blue:   #2563EB;
    --gold:   #D4A017; --bg:     #F5F7FA; --card:   #FFFFFF;
    --bdr:    #E2E8F0; --bdr2:   #CBD5E1; --text:   #0F172A;
    --mid:    #334155; --muted:  #64748B; --light:  #94A3B8;
    --green:  #15803D; --gbg:    #F0FDF4; --red:    #DC2626;
    --rbg:    #FEF2F2; --org:    #C2410C; --obg:    #FFF7ED;
    --amb:    #92400E; --abg:    #FFFBEB;
    --r: 8px; --r2: 6px;
    --sh:  0 1px 3px rgba(0,0,0,0.08), 0 1px 2px rgba(0,0,0,0.04);
    --sh2: 0 4px 16px rgba(15,37,80,0.12);
}
*, *::before, *::after { box-sizing: border-box; }
.stApp { background: var(--bg) !important; font-family: 'Inter', sans-serif !important; color: var(--text) !important; font-size: 14px !important; }
header[data-testid="stHeader"], footer, section[data-testid="stSidebar"], [data-testid="collapsedControl"], #MainMenu { display: none !important; visibility: hidden !important; }
.block-container { padding: 0 !important; max-width: 100% !important; margin: 0 !important; }

.topnav { background: var(--navy); border-bottom: 3px solid var(--gold); height: 60px; display: flex; align-items: center; justify-content: space-between; padding: 0 40px; box-shadow: 0 2px 10px rgba(15,37,80,0.25); width: 100%; }
.nav-left { display: flex; align-items: center; gap: 14px; }
.nav-icon { width: 32px; height: 32px; background: var(--gold); border-radius: 6px; display: flex; align-items: center; justify-content: center; font-size: 16px; flex-shrink: 0; }
.nav-name { font-size: 15px; font-weight: 700; color: #fff; }
.nav-tag  { font-size: 10px; color: rgba(255,255,255,0.45); letter-spacing: 0.5px; margin-top: 1px; }
.nav-date { font-size: 11px; color: rgba(255,255,255,0.30); font-family: 'JetBrains Mono', monospace; }

.pw { max-width: 100%; margin: 0; padding: 20px 24px 60px; width: 100%; }

.phdr { background: linear-gradient(120deg, var(--navy2) 0%, var(--navy) 100%); border-radius: var(--r); padding: 20px 26px; margin-bottom: 20px; display: flex; align-items: center; justify-content: space-between; box-shadow: var(--sh2); }
.phdr-title { font-size: 18px; font-weight: 800; color: #fff; letter-spacing: -0.2px; }
.phdr-sub   { font-size: 12px; color: rgba(255,255,255,0.50); margin-top: 3px; }
.phdr-badge { background: rgba(212,160,23,0.20); border: 1px solid rgba(212,160,23,0.40); color: #FCD34D; font-size: 10.5px; font-weight: 700; padding: 5px 13px; border-radius: 20px; letter-spacing: 0.6px; text-transform: uppercase; white-space: nowrap; }

.npa-banner { background: #FEF2F2; border: 1.5px solid #FECACA; border-left: 4px solid #DC2626; border-radius: var(--r); padding: 13px 18px; margin-bottom: 16px; color: #DC2626; font-weight: 700; font-size: 14px; }
.npa-info   { background: #F0FDF4; border: 1.5px solid #BBF7D0; border-left: 4px solid #15803D; border-radius: var(--r); padding: 10px 16px; margin-bottom: 12px; color: #15803D; font-size: 13px; font-weight: 600; }
.npa-warn   { background: #FFF7ED; border: 1px solid #FED7AA; border-radius: var(--r); padding: 10px 16px; margin-bottom: 12px; color: #92400E; font-size: 13px; }

.step-wrap { background: var(--card); border: 1px solid var(--bdr); border-radius: var(--r); padding: 14px 22px; margin-bottom: 18px; box-shadow: var(--sh); }
.step-row  { display: flex; align-items: center; gap: 0; }
.step-item { display: flex; align-items: center; flex: 1; gap: 8px; position: relative; }
.step-item:not(:last-child)::after { content: ''; position: absolute; left: 28px; top: 50%; transform: translateY(-50%); width: calc(100% - 28px); height: 2px; background: var(--bdr); z-index: 0; }
.step-item.done::after   { background: var(--navy); }
.step-item.active::after { background: linear-gradient(90deg,var(--navy),var(--bdr)); }
.s-num { width: 28px; height: 28px; border-radius: 50%; font-size: 11.5px; font-weight: 700; display: flex; align-items: center; justify-content: center; flex-shrink: 0; position: relative; z-index: 1; }
.s-num.done   { background: var(--navy); color: #fff; }
.s-num.active { background: var(--gold); color: var(--navy2); }
.s-num.todo   { background: #EFF2F7; color: var(--light); border: 1.5px solid var(--bdr); }
.s-lbl { font-size: 12px; font-weight: 600; white-space: nowrap; }
.s-lbl.done   { color: var(--navy); }
.s-lbl.active { color: var(--navy); }
.s-lbl.todo   { color: var(--light); }
.prog-bar  { height: 3px; background: var(--bdr); border-radius: 2px; margin-bottom: 14px; overflow: hidden; }
.prog-fill { height: 100%; background: linear-gradient(90deg, var(--navy2), var(--gold)); border-radius: 2px; transition: width 0.3s; }

.card { background: var(--card); border: 1px solid var(--bdr); border-radius: var(--r); padding: 20px 22px; margin-bottom: 16px; box-shadow: var(--sh); }
.card-hdr { display: flex; align-items: center; justify-content: space-between; margin-bottom: 16px; padding-bottom: 12px; border-bottom: 1px solid var(--bdr); }
.card-title { font-size: 15px; font-weight: 700; color: var(--navy); display: flex; align-items: center; gap: 9px; letter-spacing: -0.1px; }
.card-pip { width: 3px; height: 18px; background: var(--gold); border-radius: 2px; flex-shrink: 0; }
.card-sub { font-size: 11.5px; color: var(--muted); }
.slabel { font-size: 10.5px; font-weight: 700; color: var(--muted); letter-spacing: 0.9px; text-transform: uppercase; margin-bottom: 11px; padding-bottom: 7px; border-bottom: 1px solid var(--bdr); }

.kgrid { display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 12px; }
@media(max-width:900px) { .kgrid { grid-template-columns: repeat(2,1fr); } }
.kcard { background: var(--card); border: 1px solid var(--bdr); border-radius: var(--r); padding: 16px 18px 13px; box-shadow: var(--sh); position: relative; overflow: hidden; }
.kcard::after { content: ''; position: absolute; bottom: 0; left: 0; right: 0; height: 3px; background: linear-gradient(90deg, var(--navy), var(--gold)); }
.kcard.red-accent::after { background: linear-gradient(90deg, #DC2626, #F87171); }
.k-lbl { font-size: 10px; font-weight: 700; color: var(--muted); letter-spacing: 0.9px; text-transform: uppercase; margin-bottom: 8px; }
.k-val { font-family: 'JetBrains Mono', monospace; font-size: 26px; font-weight: 500; color: var(--navy); letter-spacing: -1px; line-height: 1; }
.k-val.red { color: #DC2626; }
.k-tag { font-size: 11px; color: var(--muted); margin-top: 6px; }

.flist { display: flex; flex-direction: column; gap: 7px; }
.fitem { display: flex; align-items: flex-start; gap: 11px; padding: 10px 14px; border-radius: 7px; border: 1px solid; font-size: 13px; }
.fitem.cr { background: var(--rbg); border-color: #FECACA; color: var(--red); }
.fitem.hi { background: var(--obg); border-color: #FED7AA; color: var(--org); }
.fitem.md { background: var(--abg); border-color: #FDE68A; color: var(--amb); }
.fbadge { font-size: 9.5px; font-weight: 700; letter-spacing: 0.7px; text-transform: uppercase; padding: 2px 7px; border-radius: 3px; flex-shrink: 0; margin-top: 1px; }
.fitem.cr .fbadge { background: var(--red); color: #fff; }
.fitem.hi .fbadge { background: var(--org); color: #fff; }
.fitem.md .fbadge { background: var(--amb); color: #fff; }
.fbody { flex: 1; line-height: 1.45; }
.fmeta { font-family: 'JetBrains Mono', monospace; font-size: 10.5px; opacity: 0.55; margin-top: 3px; }

.ar-banner { background: var(--rbg); border: 1.5px solid #FECACA; border-left: 4px solid var(--red); border-radius: var(--r); padding: 13px 18px; margin-bottom: 16px; color: var(--red); font-weight: 700; font-size: 14px; }

.stTextInput input, .stNumberInput input { background: var(--bg) !important; border: 1.5px solid var(--bdr2) !important; border-radius: var(--r2) !important; color: var(--text) !important; font-family: 'Inter', sans-serif !important; font-size: 14px !important; padding: 8px 11px !important; }
.stTextInput input:focus, .stNumberInput input:focus { border-color: #2563EB !important; box-shadow: 0 0 0 3px rgba(37,99,235,0.10) !important; background: #fff !important; outline: none !important; }
.stSelectbox > div > div { background: var(--bg) !important; border: 1.5px solid var(--bdr2) !important; border-radius: var(--r2) !important; color: var(--text) !important; font-family: 'Inter', sans-serif !important; font-size: 14px !important; }
label { color: var(--mid) !important; font-size: 13px !important; font-weight: 600 !important; font-family: 'Inter', sans-serif !important; margin-bottom: 4px !important; }

.stButton > button { background: var(--navy) !important; color: #fff !important; border: none !important; border-radius: var(--r2) !important; font-weight: 600 !important; font-size: 13.5px !important; font-family: 'Inter', sans-serif !important; padding: 9px 20px !important; box-shadow: var(--sh) !important; transition: background 0.15s, transform 0.1s !important; white-space: nowrap !important; }
.stButton > button:hover  { background: var(--navy2) !important; }
.stButton > button:active { transform: scale(0.98) !important; }
.stDownloadButton > button { background: #fff !important; border: 1.5px solid var(--bdr2) !important; color: var(--navy) !important; border-radius: var(--r2) !important; font-weight: 600 !important; font-size: 13px !important; font-family: 'Inter', sans-serif !important; padding: 9px 18px !important; transition: all 0.15s !important; }
.stDownloadButton > button:hover { background: var(--navy) !important; color: #fff !important; border-color: var(--navy) !important; }

.stDataFrame { border: 1px solid var(--bdr) !important; border-radius: var(--r) !important; overflow: hidden !important; box-shadow: var(--sh) !important; }
.stMetric { background: #fff !important; border: 1px solid var(--bdr) !important; border-radius: var(--r) !important; padding: 13px !important; box-shadow: var(--sh) !important; }
[data-testid="stMetricLabel"] { font-size: 10.5px !important; font-weight: 700 !important; color: var(--muted) !important; text-transform: uppercase !important; letter-spacing: 0.8px !important; }
[data-testid="stMetricValue"] { font-family: 'JetBrains Mono', monospace !important; font-size: 20px !important; color: var(--navy) !important; font-weight: 500 !important; }
div[data-testid="stExpander"] { background: var(--bg) !important; border: 1px solid var(--bdr) !important; border-radius: var(--r) !important; }
div[data-testid="stExpander"] summary { font-weight: 600 !important; color: var(--navy) !important; font-size: 13.5px !important; }
[data-testid="stFileUploader"] { border: 2px dashed var(--bdr2) !important; border-radius: var(--r) !important; background: #F8FAFC !important; }
.stCaption { color: var(--muted) !important; font-size: 11.5px !important; }
.stSuccess, .stInfo, .stWarning, .stError { border-radius: var(--r) !important; font-size: 13.5px !important; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

SECTORS    = list(SECTOR_CATEGORY_WEIGHTS.keys())
STEPS      = ["Application", "Financial Metrics", "Banking & Credit", "Business Health", "Advanced Risk"]
STEP_COUNT = len(STEPS)

for _k, _v in [("results", None), ("breakdown", None), ("red_flags", None),
               ("input_data", {}), ("step", 0), ("page", "Score Calculator")]:
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ═══════════════════════════════════════════════════════════════════
# MODEL LOADING — AHP (required) + NPA (optional)
# ═══════════════════════════════════════════════════════════════════

@st.cache_resource
def load_artifacts():
    # AHP model — required
    mp = MODELS_DIR / "ahp_prediction_model.pkl"
    ip = MODELS_DIR / "ahp_imputer.pkl"
    fp = MODELS_DIR / "ahp_features.pkl"
    if not (mp.exists() and ip.exists() and fp.exists()):
        return None, None, None, None, None, None, \
               "AHP model artifacts not found. Run `python train.py` and refresh."
    ahp_model   = joblib.load(mp)
    ahp_imputer = joblib.load(ip)
    ahp_feats   = joblib.load(fp)

    # NPA model — optional, enhances hybrid score
    npa_model = npa_imputer = npa_feats = None
    nmp = MODELS_DIR / "npa_model.pkl"
    nip = MODELS_DIR / "npa_imputer.pkl"
    nfp = MODELS_DIR / "npa_features.pkl"
    if nmp.exists() and nip.exists() and nfp.exists():
        try:
            npa_model   = joblib.load(nmp)
            npa_imputer = joblib.load(nip)
            npa_feats   = joblib.load(nfp)
            LOG.info("NPA model loaded — 3-way hybrid active")
        except Exception as e:
            LOG.warning("NPA model load failed: %s", e)

    return ahp_model, ahp_imputer, ahp_feats, npa_model, npa_imputer, npa_feats, None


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


# ═══════════════════════════════════════════════════════════════════
# HYBRID PREDICTION ENGINE
# ═══════════════════════════════════════════════════════════════════

def predict_company(
    input_dict: Dict[str, Any],
    ahp_model, ahp_imputer, ahp_feature_cols: List[str],
    npa_model, npa_imputer, npa_feature_cols: Optional[List[str]],
    sector: str = "general",
) -> Dict[str, Any]:
    """
    HYBRID SCORING:

    AHP only (NPA missing):
        Hybrid = 0.60 × AHP + 0.40 × ML

    AHP + NPA (both loaded):
        npa_score = (1 - npa_prob) × 5   [convert 0-1 prob → 0-5 scale]
        Hybrid = 0.50 × AHP + 0.30 × ML + 0.20 × npa_score

    This matches senior's flowchart:
        Feature Engineering (AHP) → NPA Predictor → Final Score
    """
    set_sector(sector)
    clean = {normalize_colname(k): v for k, v in (input_dict or {}).items()}
    df    = pd.DataFrame([clean])
    df    = ensure_derived_metrics(df)

    # Step 1: AHP Score (rule-based, 0-5)
    ahp_score = float(compute_ahp_score(df.iloc[0]))

    # Step 2: ML prediction of AHP score (0-5)
    df_ml = _map_categoricals(df.copy())
    for col in ahp_feature_cols:
        if col not in df_ml.columns: df_ml[col] = np.nan
    X     = df_ml[ahp_feature_cols].apply(pd.to_numeric, errors="coerce")
    X_imp = ahp_imputer.transform(X)
    ml_score = float(ahp_model.predict(X_imp)[0])

    # Step 3: NPA default probability (0-1) → convert to score (0-5)
    npa_prob  = None
    npa_score = None
    npa_alert = False
    npa_alert_msg = ""

    if npa_model is not None and npa_feature_cols is not None:
        try:
            df_npa = _map_categoricals(df.copy())
            for col in npa_feature_cols:
                if col not in df_npa.columns: df_npa[col] = np.nan
            X_npa     = df_npa[npa_feature_cols].apply(pd.to_numeric, errors="coerce")
            X_npa_imp = npa_imputer.transform(X_npa)
            npa_prob  = float(npa_model.predict_proba(X_npa_imp)[0][1])  # P(default)
            npa_score = (1.0 - npa_prob) * 5.0                           # 0-5 scale
            if npa_prob >= 0.60:
                npa_alert     = True
                npa_alert_msg = f"⚠️ HIGH NPA RISK — {round(npa_prob*100,1)}% probability of default!"
        except Exception as e:
            LOG.warning("NPA prediction failed: %s", e)

    # Step 4: Combine into Hybrid Score
    if npa_score is not None:
        hybrid_score = 0.50 * ahp_score + 0.30 * ml_score + 0.20 * npa_score
        model_used   = "AHP 50% + ML 30% + NPA 20%"
    else:
        hybrid_score = 0.60 * ahp_score + 0.40 * ml_score
        model_used   = "AHP 60% + ML 40%"

    # Step 5: Red flags + auto-reject
    flags = detect_red_flags(df.iloc[0])
    auto_rej, reject_reason = is_auto_reject(df.iloc[0])

    if npa_alert and not auto_rej:
        flags.append({
            "trigger":  "NPA_HIGH_PROBABILITY",
            "severity": "CRITICAL",
            "message":  npa_alert_msg,
            "column":   "NPA Model",
            "value":    f"{round(npa_prob*100,1)}%",
        })

    if auto_rej:
        grade, decision, risk = "D", "REJECT", "VERY HIGH RISK"
    else:
        grade, decision, risk = grade_from_score(hybrid_score)

    bd = score_breakdown(df.iloc[0], sector)

    LOG.info("Sector=%s AHP=%.3f ML=%.3f NPA=%s Hybrid=%.3f Grade=%s",
             sector, ahp_score, ml_score,
             f"{npa_prob:.3f}" if npa_prob is not None else "N/A",
             hybrid_score, grade)

    return {
        "ahp_score":     ahp_score,
        "ml_score":      ml_score,
        "npa_prob":      npa_prob,
        "npa_score":     npa_score,
        "hybrid_score":  round(hybrid_score, 4),
        "grade":         grade,
        "decision":      decision,
        "risk":          risk,
        "sector":        sector,
        "auto_reject":   auto_rej,
        "reject_reason": reject_reason,
        "npa_alert":     npa_alert,
        "npa_alert_msg": npa_alert_msg,
        "model_used":    model_used,
        "breakdown":     bd,
        "red_flags":     flags,
    }


# ═══════════════════════════════════════════════════════════════════
# PDF REPORT
# ═══════════════════════════════════════════════════════════════════

def build_pdf(company: str, inputs: dict, scores: dict, breakdown: dict,
              flags: List[dict], metrics: Optional[dict] = None) -> bytes:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import cm
        from reportlab.platypus import (Image, PageBreak, Paragraph,
                                        SimpleDocTemplate, Spacer, Table, TableStyle)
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
            ("FONTSIZE",      (0,0),(-1,-1), 9),
            ("VALIGN",        (0,0),(-1,-1), "MIDDLE"),
            ("LEFTPADDING",   (0,0),(-1,-1), 10),
            ("TOPPADDING",    (0,0),(-1,-1), 7),
            ("BOTTOMPADDING", (0,0),(-1,-1), 7),
        ]))
        return t

    npa_str = f"{scores['npa_prob']*100:.1f}%" if scores.get("npa_prob") is not None else "N/A"

    s = [Spacer(1,8), Paragraph("Executive Summary", H1), Spacer(1,8)]
    s += [Paragraph(f"Company: <b>{(company or '').strip() or 'NA'}</b>", BODY),
          Paragraph(f"Sector: <b>{scores.get('sector','General').title()}</b>", BODY),
          Paragraph(f"Model: <b>{scores.get('model_used','Hybrid')}</b>", BODY),
          Paragraph(f"Date: <b>{ts_}</b>", BODY), Spacer(1,10)]

    s.append(_tbl([
        ["Final Score (0-5)", f"{scores['hybrid_score']:.4f}"],
        ["Grade",             scores["grade"]],
        ["Decision",          scores["decision"]],
        ["Risk Band",         scores["risk"]],
        ["AHP Score",         f"{scores['ahp_score']:.4f}"],
        ["ML Score",          f"{scores['ml_score']:.4f}"],
        ["NPA Probability",   npa_str],
        ["Model Mode",        scores.get("model_used","Hybrid")],
        ["Sector",            scores.get("sector","General").title()],
        ["Auto-Reject",       "YES" if scores.get("auto_reject") else "NO"],
    ], [7.5*cm, 8.5*cm]))
    s.append(Spacer(1,12))

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        has_npa = scores.get("npa_prob") is not None
        ncols   = 3 if has_npa else 2
        fig, axes = plt.subplots(1, ncols, figsize=(5*ncols, 3.2))
        axes = list(axes)

        methods = ["AHP", "ML"]
        vals    = [scores["ahp_score"], scores["ml_score"]]
        clrs    = [NV, "#2563EB"]
        if has_npa:
            methods.append("NPA Score")
            vals.append(scores["npa_score"])
            clrs.append("#DC2626")
        methods.append("Hybrid")
        vals.append(scores["hybrid_score"])
        clrs.append(GD)

        axes[0].bar(methods, vals, color=clrs, alpha=0.88, width=0.5)
        axes[0].set_title("Method Comparison", fontweight="bold"); axes[0].set_ylim(0,5)
        axes[0].spines["top"].set_visible(False); axes[0].spines["right"].set_visible(False)

        cn = [k for k in breakdown if k != "TotalScore"]
        axes[1].barh(cn, [breakdown[k]["WeightedContribution"] for k in cn], color=NV, alpha=0.85)
        axes[1].set_title("Category Contributions", fontweight="bold")
        axes[1].spines["top"].set_visible(False); axes[1].spines["right"].set_visible(False)

        if has_npa and ncols == 3:
            p = scores["npa_prob"]
            axes[2].pie([p, 1-p], labels=["Default","Safe"],
                        colors=["#DC2626","#15803D"], autopct="%1.1f%%", startangle=90)
            axes[2].set_title("NPA Risk", fontweight="bold")

        bi = BytesIO(); fig.tight_layout()
        fig.savefig(bi, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig); bi.seek(0)
        s.append(Image(bi, width=16*cm, height=5*cm))
    except Exception as e:
        s.append(Paragraph(f"Charts unavailable: {e}", BODY))

    s.append(PageBreak())
    s += [Paragraph("Risk Analysis", H1), Spacer(1,8)]
    if flags:
        s += [Paragraph("Red Flag Triggers", H2), Spacer(1,5)]
        fr = [["Severity","Trigger","Message","Value"]]
        for f in flags:
            fr.append([f["severity"],f["trigger"],f["message"][:55],str(f["value"])])
        s.append(_tbl(fr, [2.2*cm,3*cm,9*cm,2.3*cm])); s.append(Spacer(1,10))

    s += [Paragraph("Category Breakdown (AHP)", H2), Spacer(1,5)]
    cr = [["Category","Score","Weight","Contribution"]]
    for cat, v in breakdown.items():
        if cat == "TotalScore": continue
        cr.append([cat, f"{v['CategoryScore']:.2f}", f"{v['CategoryWeight']:.0%}",
                   f"{v['WeightedContribution']:.3f}"])
    s.append(_tbl(cr, [7.5*cm,2.5*cm,2.5*cm,4*cm])); s.append(Spacer(1,10))

    s.append(PageBreak())
    if metrics:
        s += [Paragraph("Model Statistics", H1), Spacer(1,8)]
        s.append(_tbl([["Metric","Value"],
            ["R²",    str(round(float(metrics.get("r2",0) or 0),4))],
            ["MAE",   str(round(float(metrics.get("mae",0) or 0),4))],
            ["RMSE",  str(round(float(metrics.get("rmse",0) or 0),4))],
            ["MAPE%", str(round(float(metrics.get("mape",0) or 0),2))],
        ], [6*cm,10.5*cm])); s.append(Spacer(1,12))

    s += [Paragraph("Input Data Snapshot", H1), Spacer(1,8)]
    s.append(_tbl([["Field","Value"]] +
                  [[str(k), "" if v is None else str(v)] for k,v in inputs.items()],
                  [7*cm,9.5*cm]))
    doc.build(s, onFirstPage=_hf, onLaterPages=_hf)
    return buf.getvalue()


# ═══════════════════════════════════════════════════════════════════
# UI HELPERS
# ═══════════════════════════════════════════════════════════════════

def _topnav(npa_loaded: bool = False) -> None:
    mode = "AHP + NPA Hybrid" if npa_loaded else "AHP + ML Hybrid"
    st.markdown(
        f'<div class="topnav">'
        f'<div class="nav-left">'
        f'<div class="nav-icon">🏦</div>'
        f'<div><div class="nav-name">MSME Credit Scorecard</div>'
        f'<div class="nav-tag">Credit Assessment & Risk Management — {mode}</div></div>'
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
        f'<div><div class="phdr-title">{title}</div>'
        f'<div class="phdr-sub">{sub}</div></div>{b}</div>',
        unsafe_allow_html=True,
    )


def _step_bar(cur: int) -> None:
    pct   = int((cur / (STEP_COUNT - 1)) * 100) if STEP_COUNT > 1 else 0
    items = ""
    for i, lbl in enumerate(STEPS):
        if i < cur:    cls = "done"
        elif i == cur: cls = "active"
        else:          cls = "todo"
        num = "✓" if i < cur else str(i + 1)
        items += (f'<div class="step-item {cls}"><div class="s-num {cls}">{num}</div>'
                  f'<span class="s-lbl {cls}">{lbl}</span></div>')
    st.markdown(
        f'<div class="step-wrap">'
        f'<div class="prog-bar"><div class="prog-fill" style="width:{pct}%"></div></div>'
        f'<div class="step-row">{items}</div></div>',
        unsafe_allow_html=True,
    )


def _card(title: str = "", sub: str = "") -> None:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    if title:
        s = f'<span class="card-sub">{sub}</span>' if sub else ""
        st.markdown(
            f'<div class="card-hdr">'
            f'<div class="card-title"><div class="card-pip"></div>{title}</div>{s}</div>',
            unsafe_allow_html=True,
        )


def _end() -> None:
    st.markdown('</div>', unsafe_allow_html=True)


def _num(label: str, key: str, mn: Optional[float] = None, mx: Optional[float] = None) -> float:
    stored = st.session_state.get(key, None)
    val    = float(stored) if stored is not None else None
    result = st.number_input(label, key=key, value=val,
                              min_value=mn, max_value=mx, step=0.01, format="%.2f")
    return float(result) if result is not None else 0.0


def _kpi(items: List[Tuple[str, str, str]], red_last: bool = False) -> None:
    cards = ""
    for i, (l, v, t) in enumerate(items):
        cls = "red-accent" if (red_last and i == len(items)-1) else ""
        val_cls = "red" if (red_last and i == len(items)-1) else ""
        cards += (f'<div class="kcard {cls}"><div class="k-lbl">{l}</div>'
                  f'<div class="k-val {val_cls}">{v}</div>'
                  f'<div class="k-tag">{t}</div></div>')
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
            f'<div class="fitem {cls}"><span class="fbadge">{f["severity"]}</span>'
            f'<div class="fbody">{ic.get(f["severity"],"•")} {f["message"]}'
            f'<div class="fmeta">{f["column"]} = {f["value"]}</div></div></div>',
            unsafe_allow_html=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)


def _nav_btns(prev_label, prev_step, next_label, next_step,
              submit=False, ahp_model=None, ahp_imputer=None, ahp_features=None,
              npa_model=None, npa_imputer=None, npa_features=None) -> None:
    left_col, _, right_col = st.columns([1, 2, 1])
    with left_col:
        if prev_label and prev_step is not None:
            if st.button(f"← {prev_label}"):
                st.session_state.step = prev_step; st.rerun()
    with right_col:
        if submit:
            if st.button("🔍 Generate Assessment", type="primary", use_container_width=True):
                _run_scoring(ahp_model, ahp_imputer, ahp_features,
                             npa_model, npa_imputer, npa_features)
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


def _run_scoring(ahp_model, ahp_imputer, ahp_features,
                 npa_model, npa_imputer, npa_features) -> None:
    input_data = _collect()
    try:
        result = predict_company(
            input_data,
            ahp_model, ahp_imputer, ahp_features,
            npa_model, npa_imputer, npa_features,
            sector=st.session_state.get("sector_select", "general"),
        )
        st.session_state.results    = result
        st.session_state.breakdown  = result["breakdown"]
        st.session_state.red_flags  = result["red_flags"]
        st.session_state.input_data = input_data
        st.rerun()
    except Exception as e:
        LOG.exception("Scoring failed")
        st.error(f"Assessment failed: {e}")


# ═══════════════════════════════════════════════════════════════════
# STEP PAGES
# ═══════════════════════════════════════════════════════════════════

def _step0() -> None:
    _card("Application Details", "Company identity and industry sector")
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
        _num("Revenue Growth (%)",    "revenue_growth")
        _num("EBITDA Margin (%)",     "ebitda_margin")
        _num("EBIT Margin (%)",       "ebit_margin")
    with c2:
        st.markdown('<div class="slabel">Returns</div>', unsafe_allow_html=True)
        _num("Return on Equity (%)",  "roe")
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


def _step4(ahp_model, ahp_imputer, ahp_features,
           npa_model, npa_imputer, npa_features) -> None:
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
    _nav_btns("Business Health", 3, None, None, submit=True,
              ahp_model=ahp_model, ahp_imputer=ahp_imputer, ahp_features=ahp_features,
              npa_model=npa_model, npa_imputer=npa_imputer, npa_features=npa_features)


# ═══════════════════════════════════════════════════════════════════
# RESULTS PAGE
# ═══════════════════════════════════════════════════════════════════

def _show_results() -> None:
    results   = st.session_state.results
    breakdown = st.session_state.breakdown
    flags     = st.session_state.red_flags or []
    idata     = st.session_state.input_data
    company   = idata.get("company name", "—") or "—"
    sector    = results.get("sector", "general").title()
    npa_prob  = results.get("npa_prob")
    npa_loaded = npa_prob is not None

    _phdr(
        f"Assessment Result — {company}",
        f"Sector: {sector}  ·  {results.get('model_used','')}  ·  {datetime.now().strftime('%d %b %Y, %H:%M')}",
        results["decision"],
    )

    if results.get("auto_reject"):
        st.markdown(
            f'<div class="ar-banner">⛔ AUTO-REJECT TRIGGERED — {results.get("reject_reason","")}</div>',
            unsafe_allow_html=True,
        )

    if results.get("npa_alert"):
        st.markdown(
            f'<div class="npa-banner">{results.get("npa_alert_msg","")}</div>',
            unsafe_allow_html=True,
        )

    # Score KPIs
    _card("Score Summary", results.get("model_used","Hybrid Model"))
    _kpi([
        ("Final Score (0–5)", f"{results['hybrid_score']:.3f}", "Hybrid weighted"),
        ("Credit Grade",       results["grade"],                 "Policy grade"),
        ("Decision",           results["decision"],              "Recommendation"),
        ("Risk Classification", results["risk"],                 f"Sector: {sector}"),
    ])
    _end()

    # Method comparison
    _card("Method Comparison", "Individual model scores vs Final Hybrid")
    method_rows = [
        {"Method": "AHP (Rule-Based)",
         "Score": round(results["ahp_score"], 3),
         "Grade": grade_from_score(results["ahp_score"])[0],
         "Decision": grade_from_score(results["ahp_score"])[1],
         "Weight": "50%" if npa_loaded else "60%"},
        {"Method": "ML Model",
         "Score": round(results["ml_score"], 3),
         "Grade": grade_from_score(results["ml_score"])[0],
         "Decision": grade_from_score(results["ml_score"])[1],
         "Weight": "30%" if npa_loaded else "40%"},
    ]
    if npa_loaded:
        npa_s = results["npa_score"]
        method_rows.append({
            "Method":   "NPA Model (Default Risk)",
            "Score":    round(npa_s, 3),
            "Grade":    grade_from_score(npa_s)[0],
            "Decision": grade_from_score(npa_s)[1],
            "Weight":   "20%",
        })
    method_rows.append({
        "Method":   "★ Hybrid (Final)",
        "Score":    round(results["hybrid_score"], 3),
        "Grade":    results["grade"],
        "Decision": results["decision"],
        "Weight":   "100%",
    })

    c1, c2 = st.columns([3, 1])
    with c1:
        st.dataframe(pd.DataFrame(method_rows), hide_index=True, use_container_width=True)
    with c2:
        st.metric("AHP Score",    f"{results['ahp_score']:.3f}")
        st.metric("ML Score",     f"{results['ml_score']:.3f}")
        if npa_loaded:
            st.metric("NPA Prob", f"{npa_prob*100:.1f}%",
                      delta="HIGH RISK" if results.get("npa_alert") else "Normal",
                      delta_color="inverse" if results.get("npa_alert") else "normal")
        st.metric("Hybrid Score", f"{results['hybrid_score']:.3f}")
    _end()

    # NPA details card
    if npa_loaded:
        _card("NPA Risk Analysis", "Probability of default / Non-Performing Asset")
        npa_pct = npa_prob * 100
        col1, col2, col3 = st.columns(3)
        col1.metric("Default Probability", f"{npa_pct:.1f}%",
                    delta="HIGH" if npa_pct>=60 else ("MEDIUM" if npa_pct>=40 else "LOW"),
                    delta_color="inverse" if npa_pct>=60 else "normal")
        col2.metric("NPA Score (0–5)", f"{results['npa_score']:.3f}",
                    help="Formula: (1 - default_prob) × 5")
        col3.metric("Weight in Hybrid", "20%")
        if npa_pct >= 60:
            st.error(f"⛔ Default probability **{npa_pct:.1f}%** — CRITICAL NPA RISK")
        elif npa_pct >= 40:
            st.warning(f"⚠️ Default probability **{npa_pct:.1f}%** — Monitor closely")
        else:
            st.success(f"✅ Default probability **{npa_pct:.1f}%** — Within acceptable range")
        _end()

    # Category breakdown
    _card("Category Breakdown (AHP)", f"Sector-weighted scores — {sector}")
    cat_df = pd.DataFrame([
        {"Category": k, "Score (1–5)": round(v["CategoryScore"],3),
         "Weight": f"{v['CategoryWeight']:.0%}",
         "Contribution": round(v["WeightedContribution"],4)}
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

    # Red flags
    _card("Risk Triggers & Red Flags", "Early warning indicators")
    _flags(flags)
    _end()

    st.info(f"📌 {get_risk_interpretation(results['hybrid_score'])}")

    # Export
    _card("Export Report")
    result_df = pd.DataFrame([{
        "Company":          idata.get("company name",""),
        "Sector":           results.get("sector",""),
        "Model Used":       results.get("model_used",""),
        "Hybrid Score":     results["hybrid_score"],
        "AHP Score":        results["ahp_score"],
        "ML Score":         results["ml_score"],
        "NPA Probability":  f"{npa_prob*100:.1f}%" if npa_loaded else "N/A",
        "NPA Score (0-5)":  round(results["npa_score"],3) if npa_loaded else "N/A",
        "Grade":            results["grade"],
        "Decision":         results["decision"],
        "Risk Band":        results["risk"],
        "Auto_Reject":      results.get("auto_reject", False),
        **idata,
    }])
    flags_df    = pd.DataFrame(flags) if flags else pd.DataFrame()
    excel_bytes = to_excel_bytes({
        "Score_Result":       result_df,
        "Red_Flags":          flags_df,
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
            pdf = build_pdf(idata.get("company name",""), idata, results,
                            breakdown, flags, read_metrics())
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


# ═══════════════════════════════════════════════════════════════════
# PAGE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════

def page_score_calculator(ahp_model, ahp_imputer, ahp_features,
                           npa_model, npa_imputer, npa_features) -> None:
    if st.session_state.results is not None:
        _show_results(); return

    npa_loaded = npa_model is not None
    badge      = "AHP + NPA 3-Way Hybrid" if npa_loaded else "AHP + ML Hybrid"
    _phdr("Credit Score Calculator",
          "Complete all 5 steps to generate a hybrid credit assessment", badge)

    if npa_loaded:
        st.markdown(
            '<div class="npa-info">✅ NPA Model loaded — '
            'Final Score = 50% AHP + 30% ML + 20% NPA Risk</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="npa-warn">⚠️ NPA model not found — '
            'Standard hybrid: 60% AHP + 40% ML. '
            'Add npa_model.pkl to src/models/ for enhanced scoring.</div>',
            unsafe_allow_html=True,
        )

    step = st.session_state.step
    _step_bar(step)
    if   step == 0: _step0()
    elif step == 1: _step1()
    elif step == 2: _step2()
    elif step == 3: _step3()
    elif step == 4: _step4(ahp_model, ahp_imputer, ahp_features,
                           npa_model, npa_imputer, npa_features)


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


def page_batch(ahp_model, ahp_imputer, ahp_features,
               npa_model, npa_imputer, npa_features) -> None:
    npa_loaded = npa_model is not None
    badge      = "3-Way Hybrid" if npa_loaded else "AHP + ML"
    _phdr("Batch Credit Processing",
          "Upload an Excel workbook to score multiple companies", badge)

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
    if not st.button("Run Batch Assessment →", type="primary", use_container_width=True):
        return

    from common import (ahp_breakdown, build_actual_vs_predicted,
                        compute_model_statistics, detect_red_flags, is_auto_reject)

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
            for f in ahp_features:
                if f not in df_ml.columns: df_ml[f] = np.nan
            X     = df_ml[ahp_features].apply(pd.to_numeric, errors="coerce")
            X_imp = ahp_imputer.transform(X)
            df["ML_Score"] = ahp_model.predict(X_imp).astype(float)

            if npa_loaded and npa_features is not None:
                try:
                    df_npa = _map_categoricals(df.copy())
                    for f in npa_features:
                        if f not in df_npa.columns: df_npa[f] = np.nan
                    X_npa     = df_npa[npa_features].apply(pd.to_numeric, errors="coerce")
                    X_npa_imp = npa_imputer.transform(X_npa)
                    probs      = npa_model.predict_proba(X_npa_imp)[:, 1]
                    df["NPA_Prob"]  = probs
                    df["NPA_Score"] = (1 - probs) * 5
                    df["Hybrid_Score"] = (0.50 * df["AHP_Score"] +
                                          0.30 * df["ML_Score"]  +
                                          0.20 * df["NPA_Score"])
                except Exception as e:
                    LOG.warning("Batch NPA failed: %s", e)
                    df["NPA_Prob"]     = np.nan
                    df["NPA_Score"]    = np.nan
                    df["Hybrid_Score"] = 0.60 * df["AHP_Score"] + 0.40 * df["ML_Score"]
            else:
                df["NPA_Prob"]     = np.nan
                df["NPA_Score"]    = np.nan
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
                nb = df_ml[ahp_features].apply(pd.to_numeric, errors="coerce")
                w  = {c: 1.0 for c in nb.columns}
                df["TOPSIS"] = topsis_score(nb, w).values if topsis_score else np.nan
                df["VIKOR"]  = vikor_score(nb, w).values  if vikor_score  else np.nan
            except Exception:
                df["TOPSIS"] = np.nan; df["VIKOR"] = np.nan

            cols = [c for c in ["company name","Sector","AHP_Score","ML_Score",
                    "NPA_Prob","NPA_Score","Hybrid_Score","Grade","Decision",
                    "Risk_Band","TOPSIS","VIKOR","Auto_Reject"] if c in df.columns]
            sc = df[cols].sort_values("Hybrid_Score", ascending=False).reset_index(drop=True)
            sc.insert(0, "Rank", range(1, len(sc)+1))
            sc.insert(0, "Source_Sheet", sheet_name)
            all_scores.append(sc); sheet_scores[sheet_name] = sc

            avp = build_actual_vs_predicted(df, ahp_model, ahp_imputer, ahp_features)
            avp.insert(0, "Source_Sheet", sheet_name); avp.insert(1, "Sector", sector)
            all_avp.append(avp)
            if "Actual_AHP" in avp.columns and "Predicted_ML" in avp.columns:
                s2 = compute_model_statistics(avp["Actual_AHP"].astype(float),
                                              avp["Predicted_ML"].astype(float))
                all_stats.append(pd.DataFrame([{
                    "Sheet": sheet_name, "Sector": sector, "N": s2["n"],
                    "R2": round(s2["r2"],4), "MAE": round(s2["mae"],4),
                    "RMSE": round(s2["rmse"],4), "MAPE_%": round(s2["mape"],2),
                    "Rating": "EXCELLENT" if s2["r2"]>0.8 else ("GOOD" if s2["r2"]>0.6 else "FAIR"),
                }]))
            for _, row in df.iterrows():
                for flag in detect_red_flags(row):
                    flag["Company"]      = row.get("company name","Unknown")
                    flag["Source_Sheet"] = sheet_name
                    all_flags_l.append(flag)
            for _, row in df.iterrows():
                bd = ahp_breakdown(row)
                for cat, v in bd.items():
                    if cat == "TotalScore": continue
                    all_bd.append({"Sheet": sheet_name,
                                   "Company": row.get("company name","Unknown"),
                                   "Sector": sector, "Category": cat,
                                   "Score": v["CategoryScore"],
                                   "Weight": v["CategoryWeight"],
                                   "Contribution": v["Contribution"]})

    out: Dict[str, pd.DataFrame] = {}
    if all_scores:
        summary = pd.concat(all_scores, ignore_index=True).sort_values(
            "Hybrid_Score", ascending=False).reset_index(drop=True)
        summary.insert(0, "Overall_Rank", range(1, len(summary)+1))
        out["Summary_All"] = summary
        for sn, sc_df in sheet_scores.items():
            out[f"Score_{sn[:24]}"] = sc_df
    if all_avp:    out["ActualVsPredicted"] = pd.concat(all_avp, ignore_index=True)
    if all_stats:  out["Model_Statistics"]  = pd.concat(all_stats, ignore_index=True)
    if all_flags_l:
        ff = pd.DataFrame(all_flags_l).sort_values(
            "severity",
            key=lambda s: s.map({"CRITICAL":4,"HIGH":3,"MEDIUM":2,"LOW":1}).fillna(0),
            ascending=False)
        out["Red_Flags"] = ff
    if all_bd:
        out["Category_Breakdown"] = pd.DataFrame(all_bd)

    excel_bytes = to_excel_bytes(out)

    if all_scores:
        merged = pd.concat(all_scores, ignore_index=True)
        gd     = merged["Grade"].value_counts().to_dict() if "Grade" in merged.columns else {}
        ac     = int(merged["Auto_Reject"].sum()) if "Auto_Reject" in merged.columns else 0
        _card("Batch Results Summary")
        _kpi([
            ("Total Scored", str(len(merged)),                        ""),
            ("Grade A",      str(gd.get("A",0)),                      "Approve"),
            ("Grade B",      str(gd.get("B",0)),                      "Approve"),
            ("Grade C/D",    str(gd.get("C",0)+gd.get("D",0)),       "Review / Reject"),
        ])
        if npa_loaded and "NPA_Prob" in merged.columns:
            high_npa = int((merged["NPA_Prob"] >= 0.60).sum())
            if high_npa:
                st.error(f"⛔ {high_npa} companies have NPA probability ≥ 60%")
        if ac: st.error(f"⛔ {ac} companies triggered Auto-Reject")
        if all_flags_l: st.warning(f"⚠️ {len(all_flags_l)} red flag triggers across all companies")
        _end()

    st.download_button("📥 Download Full Scorecard Workbook", data=excel_bytes,
        file_name=f"MSME_Scorecard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True)


def page_model_stats(npa_model) -> None:
    npa_loaded = npa_model is not None
    _phdr("Model Statistics",
          "Statistical validation of the hybrid scoring model",
          "3-Way Hybrid" if npa_loaded else "AHP + ML")

    if npa_loaded:
        st.markdown(
            '<div class="npa-info">✅ NPA Model active — '
            'Scoring: 50% AHP + 30% ML + 20% NPA</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="npa-warn">⚠️ NPA model not loaded. '
            'Standard hybrid: 60% AHP + 40% ML</div>',
            unsafe_allow_html=True,
        )

    m = read_metrics()
    if not m:
        st.warning("No model metrics found. Run `python train.py` first."); return

    _card("AHP Model Performance", "Training + validation accuracy")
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
        cv_mean = float(m.get("cv_mean",0) or 0)
        cv_std  = float(m.get("cv_std",0)  or 0)
        st.write(f"**Mean R²:** `{cv_mean:.4f}` ± `{cv_std:.4f}`")
        if isinstance(m.get("cv_scores"), list) and m["cv_scores"]:
            st.dataframe(pd.DataFrame({
                "Fold": [f"Fold {i+1}" for i in range(len(m["cv_scores"]))],
                "R²":   [round(float(s),4) for s in m["cv_scores"]],
            }), hide_index=True, use_container_width=True)
        _end()

    _card("Hybrid Scoring Weight Distribution")
    st.dataframe(pd.DataFrame([
        {"Mode": "NPA Model Loaded",
         "AHP Weight": "50%", "ML Weight": "30%", "NPA Weight": "20%",
         "Status": "✅ Active" if npa_loaded else "— NPA model missing"},
        {"Mode": "NPA Model Missing",
         "AHP Weight": "60%", "ML Weight": "40%", "NPA Weight": "—",
         "Status": "✅ Active" if not npa_loaded else "—"},
    ]), hide_index=True, use_container_width=True)
    _end()

    avp_path = MODELS_DIR / "actual_vs_predicted.csv"
    if avp_path.exists():
        _card("Actual vs Predicted", "Training set comparison")
        avp = pd.read_csv(avp_path)
        st.dataframe(avp, hide_index=True, use_container_width=True)
        st.download_button("Download CSV", data=avp.to_csv(index=False),
                           file_name="actual_vs_predicted.csv", mime="text/csv")
        _end()

    _card("Sector-Wise Category Weights", "AHP weight distribution per sector")
    rows = [{"Sector": sector, **cat_w} for sector, cat_w in SECTOR_CATEGORY_WEIGHTS.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    _end()


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main() -> None:
    ahp_model, ahp_imputer, ahp_features, \
    npa_model, npa_imputer, npa_features, err = load_artifacts()

    npa_loaded = npa_model is not None
    _topnav(npa_loaded)
    st.markdown('<div class="pw">', unsafe_allow_html=True)

    if err:
        st.error(err)
    else:
        page = st.session_state.page
        if page == "Score Calculator":
            page_score_calculator(ahp_model, ahp_imputer, ahp_features,
                                  npa_model, npa_imputer, npa_features)
        elif page == "Batch Processing":
            page_batch(ahp_model, ahp_imputer, ahp_features,
                       npa_model, npa_imputer, npa_features)
        else:
            page_model_stats(npa_model)

    st.markdown('</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()