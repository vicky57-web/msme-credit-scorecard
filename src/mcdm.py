# from __future__ import annotations

# import numpy as np
# import pandas as pd


# def _to_numeric_df(df: pd.DataFrame) -> pd.DataFrame:
#     x = df.copy()
#     for c in x.columns:
#         x[c] = pd.to_numeric(x[c], errors="coerce")
#     return x


# def _fill_missing(x: pd.DataFrame) -> pd.DataFrame:
#     # median per column; if all-NaN column, fill 0
#     med = x.median(numeric_only=True)
#     x2 = x.fillna(med)
#     x2 = x2.fillna(0.0)
#     return x2


# def _weights_array(cols: list[str], weights: dict[str, float] | None) -> np.ndarray:
#     if not weights:
#         w = np.ones(len(cols), dtype=float)
#     else:
#         w = np.array([float(weights.get(c, 1.0)) for c in cols], dtype=float)

#     s = float(np.sum(w))
#     if s == 0:
#         return np.ones(len(cols), dtype=float) / len(cols)
#     return w / s


# def _vector_normalize(mat: np.ndarray) -> np.ndarray:
#     # classic TOPSIS normalization: x_ij / sqrt(sum_i x_ij^2)
#     denom = np.sqrt((mat ** 2).sum(axis=0))
#     denom = np.where(denom == 0, 1.0, denom)
#     return mat / denom


# def topsis_score(
#     df: pd.DataFrame,
#     weights: dict[str, float] | None = None,
#     benefit_cols: set[str] | None = None,
# ) -> pd.Series:
#     """
#     TOPSIS closeness score in [0,1] (higher is better)

#     - Handles missing values
#     - Handles constant columns
#     - Handles single-row input: returns 0.5 (neutral)
#     """
#     if df is None or df.empty:
#         return pd.Series([], dtype=float, name="TOPSIS")

#     # If only 1 alternative, TOPSIS isn't meaningful => neutral
#     if len(df) < 2:
#         return pd.Series([0.5] * len(df), index=df.index, name="TOPSIS")

#     x = _fill_missing(_to_numeric_df(df))
#     cols = list(x.columns)
#     w = _weights_array(cols, weights)

#     mat = x.to_numpy(dtype=float)
#     norm = _vector_normalize(mat)
#     v = norm * w  # weighted normalized matrix

#     benefit = benefit_cols or set(cols)
#     ideal_best = np.zeros(len(cols), dtype=float)
#     ideal_worst = np.zeros(len(cols), dtype=float)

#     for j, c in enumerate(cols):
#         col = v[:, j]
#         if c in benefit:
#             ideal_best[j] = np.max(col)
#             ideal_worst[j] = np.min(col)
#         else:
#             ideal_best[j] = np.min(col)
#             ideal_worst[j] = np.max(col)

#     d_best = np.sqrt(((v - ideal_best) ** 2).sum(axis=1))
#     d_worst = np.sqrt(((v - ideal_worst) ** 2).sum(axis=1))

#     denom = d_best + d_worst
#     score = np.where(denom == 0, 0.5, (d_worst / denom))

#     # clamp
#     score = np.clip(score, 0.0, 1.0)
#     return pd.Series(score, index=df.index, name="TOPSIS")


# def vikor_score(
#     df: pd.DataFrame,
#     weights: dict[str, float] | None = None,
#     v: float = 0.5,
#     benefit_cols: set[str] | None = None,
# ) -> pd.Series:
#     """
#     VIKOR compromise score in [0,1] (higher is better)

#     - Computes S (group utility) and R (individual regret)
#     - Converts Q (lower is better) into score (higher is better)
#     - Handles missing/constant columns
#     - Handles single-row input: returns 0.5 (neutral)
#     """
#     if df is None or df.empty:
#         return pd.Series([], dtype=float, name="VIKOR")

#     # If only 1 alternative, VIKOR isn't meaningful => neutral
#     if len(df) < 2:
#         return pd.Series([0.5] * len(df), index=df.index, name="VIKOR")

#     x = _fill_missing(_to_numeric_df(df))
#     cols = list(x.columns)
#     w = _weights_array(cols, weights)

#     benefit = benefit_cols or set(cols)

#     f_star = np.zeros(len(cols), dtype=float)
#     f_minus = np.zeros(len(cols), dtype=float)

#     for j, c in enumerate(cols):
#         col = x.iloc[:, j].to_numpy(dtype=float)
#         if c in benefit:
#             f_star[j] = np.max(col)
#             f_minus[j] = np.min(col)
#         else:
#             f_star[j] = np.min(col)
#             f_minus[j] = np.max(col)

#     mat = x.to_numpy(dtype=float)
#     denom = (f_star - f_minus)
#     denom = np.where(denom == 0, 1.0, denom)  # avoid div0 for constant columns

#     # normalized distance to best
#     d = (f_star - mat) / denom
#     d = np.clip(d, 0.0, 1.0)

#     S = (d * w).sum(axis=1)
#     R = (d * w).max(axis=1)

#     S_star, S_minus = np.min(S), np.max(S)
#     R_star, R_minus = np.min(R), np.max(R)

#     denomS = (S_minus - S_star) if (S_minus - S_star) != 0 else 1.0
#     denomR = (R_minus - R_star) if (R_minus - R_star) != 0 else 1.0

#     Q = v * (S - S_star) / denomS + (1.0 - v) * (R - R_star) / denomR

#     q_min, q_max = float(np.min(Q)), float(np.max(Q))
#     if (q_max - q_min) == 0:
#         out = np.ones_like(Q) * 0.5
#     else:
#         # convert to "higher is better"
#         out = 1.0 - ((Q - q_min) / (q_max - q_min))

#     out = np.clip(out, 0.0, 1.0)
#     return pd.Series(out, index=df.index, name="VIKOR")


"""
mcdm.py  ─  TOPSIS & VIKOR  |  Multi-Criteria Decision Making
=============================================================
Both return pd.Series in [0,1] (higher = better).
Handles: missing values, constant columns, single-row edge cases.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def _to_num(df: pd.DataFrame) -> pd.DataFrame:
    return df.apply(pd.to_numeric, errors="coerce")


def _fill(x: pd.DataFrame) -> pd.DataFrame:
    return x.fillna(x.median(numeric_only=True)).fillna(0.0)


def _weights(cols: list, w: dict | None) -> np.ndarray:
    arr = np.array([float((w or {}).get(c, 1.0)) for c in cols], dtype=float)
    s   = arr.sum()
    return arr / s if s else np.ones(len(cols)) / len(cols)


def topsis_score(df: pd.DataFrame, weights: dict | None = None) -> pd.Series:
    if df is None or df.empty:
        return pd.Series([], dtype=float, name="TOPSIS")
    if len(df) < 2:
        return pd.Series([0.5] * len(df), index=df.index, name="TOPSIS")

    x    = _fill(_to_num(df))
    cols = list(x.columns)
    w    = _weights(cols, weights)

    mat  = x.to_numpy(dtype=float)
    denom = np.sqrt((mat ** 2).sum(axis=0))
    denom = np.where(denom == 0, 1.0, denom)
    v     = (mat / denom) * w

    best  = v.max(axis=0)
    worst = v.min(axis=0)

    d_best  = np.sqrt(((v - best)  ** 2).sum(axis=1))
    d_worst = np.sqrt(((v - worst) ** 2).sum(axis=1))
    denom_c = d_best + d_worst

    score = np.where(denom_c == 0, 0.5, d_worst / denom_c)
    return pd.Series(np.clip(score, 0.0, 1.0), index=df.index, name="TOPSIS")


def vikor_score(df: pd.DataFrame, weights: dict | None = None, v: float = 0.5) -> pd.Series:
    if df is None or df.empty:
        return pd.Series([], dtype=float, name="VIKOR")
    if len(df) < 2:
        return pd.Series([0.5] * len(df), index=df.index, name="VIKOR")

    x    = _fill(_to_num(df))
    cols = list(x.columns)
    w    = _weights(cols, weights)

    mat    = x.to_numpy(dtype=float)
    f_star = mat.max(axis=0)
    f_min  = mat.min(axis=0)

    denom = np.where((f_star - f_min) == 0, 1.0, f_star - f_min)
    d     = np.clip((f_star - mat) / denom, 0.0, 1.0)

    S = (d * w).sum(axis=1)
    R = (d * w).max(axis=1)

    dS = max(float(S.max() - S.min()), 1e-9)
    dR = max(float(R.max() - R.min()), 1e-9)

    Q = v * (S - S.min()) / dS + (1.0 - v) * (R - R.min()) / dR

    q_min, q_max = float(Q.min()), float(Q.max())
    out = (
        np.ones_like(Q) * 0.5
        if (q_max - q_min) < 1e-9
        else 1.0 - (Q - q_min) / (q_max - q_min)
    )
    return pd.Series(np.clip(out, 0.0, 1.0), index=df.index, name="VIKOR")