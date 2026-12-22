"""Non-parametric statistical tests, BH-FDR control, and mixed-effects Binomial GLMMs."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .constants import METRIC_NAMES, MODES_14


def bh_fdr(pvals: Any) -> np.ndarray:
    """Apply Benjamini-Hochberg false discovery rate (FDR) correction."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([])
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q_ordered = np.minimum.accumulate(ranked[::-1])[::-1]
    q_ordered = np.clip(q_ordered, 0.0, 1.0)
    q = np.empty_like(q_ordered)
    q[order] = q_ordered
    return q


def wilson_ci(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Compute Wilson score confidence interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def fit_random_intercept_glmm(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    l2_pen: float = 2.0,
) -> Dict[str, Any]:
    """Fit a Binomial GLMM with logit link and framework random intercepts.

    Model:
        logit P(y_ij = 1 | x_ij, u_j) = beta_0 + x_ij^T beta + u_j,  u_j ~ N(0, sigma_u^2)
    """
    n, p = X.shape
    uniq_g, g_idx = np.unique(groups, return_inverse=True)
    n_groups = len(uniq_g)

    overall_p = float(np.clip(np.mean(y), 1e-3, 1.0 - 1e-3))
    overall_lo = math.log(overall_p / (1.0 - overall_p))
    g_lo = []
    for j in range(n_groups):
        mask = g_idx == j
        pj = (np.sum(y[mask]) + 0.5) / (np.sum(mask) + 1.0)
        g_lo.append(math.log(pj / (1.0 - pj)) - overall_lo)
    sigma_u2_init = max(0.05, float(np.var(g_lo)))

    def obj(params: np.ndarray) -> float:
        b0 = params[0]
        beta = params[1 : 1 + p]
        u = params[1 + p :]
        eta = np.clip(b0 + X @ beta + u[g_idx], -20.0, 20.0)
        ll = np.sum(y * eta - np.log1p(np.exp(eta)))
        pen = 0.5 * l2_pen * np.sum(beta ** 2) + 0.5 * np.sum(u ** 2) / sigma_u2_init
        return float(-ll + pen)

    def grad(params: np.ndarray) -> np.ndarray:
        b0 = params[0]
        beta = params[1 : 1 + p]
        u = params[1 + p :]
        eta = np.clip(b0 + X @ beta + u[g_idx], -20.0, 20.0)
        prob = 1.0 / (1.0 + np.exp(-eta))
        res = prob - y
        gb0 = np.sum(res)
        gbeta = X.T @ res + l2_pen * beta
        gu = np.bincount(g_idx, weights=res, minlength=n_groups) + u / sigma_u2_init
        return np.concatenate([[gb0], gbeta, gu])

    init_params = np.zeros(1 + p + n_groups)
    init_params[0] = overall_lo
    init_params[1 + p :] = np.array(g_lo)
    opt = minimize(obj, init_params, jac=grad, method="BFGS", options={"maxiter": 300})
    params = opt.x
    b0 = params[0]
    beta = params[1 : 1 + p]
    u = params[1 + p :]

    eta = np.clip(b0 + X @ beta + u[g_idx], -20.0, 20.0)
    prob = 1.0 / (1.0 + np.exp(-eta))
    weights = prob * (1.0 - prob)
    x_design = np.column_stack([np.ones(n), X])
    h_bb = (x_design.T * weights) @ x_design + np.diag([1e-4] + [l2_pen] * p)
    cov_bb = np.linalg.pinv(h_bb)
    se_beta = np.sqrt(np.maximum(1e-8, np.diag(cov_bb)[1:]))
    z_scores = beta / se_beta
    p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_scores)))

    var_f = float(np.var(X @ beta))
    var_u = float(np.var(u[g_idx]))
    var_e = (math.pi ** 2) / 3.0
    denom = var_f + var_u + var_e
    return {
        "beta": beta.tolist(),
        "se": se_beta.tolist(),
        "z": z_scores.tolist(),
        "p": p_vals.tolist(),
        "R2_m": float(var_f / denom),
        "R2_c": float((var_f + var_u) / denom),
        "var_f": var_f,
        "var_u": var_u,
        "u_intercepts": {str(uniq_g[j]): float(u[j]) for j in range(n_groups)},
    }


def _group_summary(values: np.ndarray) -> Dict[str, Any]:
    if len(values) == 0:
        return {"n": 0, "mean": 0.0, "sd": 0.0, "median": 0.0, "iqr": 0.0}
    return {
        "n": int(len(values)),
        "mean": float(np.mean(values)),
        "sd": float(np.std(values)),
        "median": float(np.median(values)),
        "iqr": float(np.percentile(values, 75) - np.percentile(values, 25)),
    }


def run_rq1_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute non-overlapping binary Mann-Whitney U tests (each category vs. Success) and BH-FDR.

    Because failure categories (Cat 1, Cat 2, Cat 3) overlap on multi-failure traces,
    omnibus Kruskal-Wallis across [Success, Cat 1, Cat 2, Cat 3] violates group independence.
    Instead, each failure category (and AnyFailure) is tested in a binary comparison against
    the mutually exclusive Success group. Rank-biserial correlation ``r_rb`` is signed such
    that positive values indicate higher metric values in the failure group than in Success.
    """
    rq1_metrics: Dict[str, Any] = {}
    all_pvals_fail: List[float] = []
    all_pvals_c1: List[float] = []
    all_pvals_c2: List[float] = []
    all_pvals_c3: List[float] = []
    all_pvals_mw_36: List[float] = []
    metric_keys_order: List[str] = []

    for k in METRIC_NAMES:
        col = f"{k}_AT"
        g_succ = df.loc[df["success"] == 1, col].values
        g_c1 = df.loc[df["cat_1"] == 1, col].values
        g_c2 = df.loc[df["cat_2"] == 1, col].values
        g_c3 = df.loc[df["cat_3"] == 1, col].values
        g_fail = df.loc[df["any_failure"] == 1, col].values

        def _mw(group_a: np.ndarray) -> Tuple[float, float, float]:
            if len(group_a) == 0 or len(g_succ) == 0:
                return 0.0, 0.0, 1.0
            u_stat, p_val = stats.mannwhitneyu(group_a, g_succ, alternative="two-sided")
            r_rb = float((2.0 * u_stat) / (len(group_a) * len(g_succ)) - 1.0)
            return float(u_stat), r_rb, float(p_val)

        u_fs, r_fs, p_fs = _mw(g_fail)
        u_c1, r_c1, p_c1 = _mw(g_c1)
        u_c2, r_c2, p_c2 = _mw(g_c2)
        u_c3, r_c3, p_c3 = _mw(g_c3)

        rq1_metrics[k] = {
            "u_fail_vs_succ": u_fs,
            "r_rb_fail_vs_succ": r_fs,
            "p_fail_vs_succ": p_fs,
            "u_c1": u_c1,
            "r_rb_c1": r_c1,
            "p_c1": p_c1,
            "u_c2": u_c2,
            "r_rb_c2": r_c2,
            "p_c2": p_c2,
            "u_c3": u_c3,
            "r_rb_c3": r_c3,
            "p_c3": p_c3,
            "groups": {
                "Success": _group_summary(g_succ),
                "AnyFailure": _group_summary(g_fail),
                "Cat1": _group_summary(g_c1),
                "Cat2": _group_summary(g_c2),
                "Cat3": _group_summary(g_c3),
            },
        }
        all_pvals_fail.append(p_fs)
        all_pvals_c1.append(p_c1)
        all_pvals_c2.append(p_c2)
        all_pvals_c3.append(p_c3)
        all_pvals_mw_36.extend([p_c1, p_c2, p_c3])
        metric_keys_order.append(k)

    q_fail = bh_fdr(all_pvals_fail)
    q_c1_fam = bh_fdr(all_pvals_c1)
    q_c2_fam = bh_fdr(all_pvals_c2)
    q_c3_fam = bh_fdr(all_pvals_c3)
    q_mw_36 = bh_fdr(all_pvals_mw_36)
    for idx, k in enumerate(metric_keys_order):
        qc1 = float(q_mw_36[idx * 3 + 0])
        qc2 = float(q_mw_36[idx * 3 + 1])
        qc3 = float(q_mw_36[idx * 3 + 2])
        rq1_metrics[k]["q_fail_vs_succ"] = float(q_fail[idx])
        rq1_metrics[k]["q_c1_fam"] = float(q_c1_fam[idx])
        rq1_metrics[k]["q_c2_fam"] = float(q_c2_fam[idx])
        rq1_metrics[k]["q_c3_fam"] = float(q_c3_fam[idx])
        rq1_metrics[k]["q_c1"] = qc1
        rq1_metrics[k]["q_c2"] = qc2
        rq1_metrics[k]["q_c3"] = qc3
        rq1_metrics[k]["min_q_cat"] = float(min(qc1, qc2, qc3))
        rq1_metrics[k]["n_sig_cats"] = int(sum(q < 0.05 for q in (qc1, qc2, qc3)))
    return rq1_metrics


def run_rq2_analysis(
    df: pd.DataFrame,
    matched_size: int = 851,
    random_state: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fit Binomial GLMMs on full corpus and matched deduplicated subset."""
    feat_cols_at = [f"{k}_AT" for k in METRIC_NAMES]
    x_12 = StandardScaler().fit_transform(df[feat_cols_at].values)
    log_l = StandardScaler().fit_transform(np.log1p(df[["L_AT"]].values))
    x_glmm = np.hstack([x_12, log_l])
    groups = df["mas_name"].values

    targets_rq2 = ["any_failure", "cat_1", "cat_2", "cat_3"] + [f"mode_{m}" for m in MODES_14]
    rq2_models: Dict[str, Any] = {}
    raw_p_all: List[float] = []

    for tgt in targets_rq2:
        y_vec = df[tgt].values.astype(float)
        res_m = fit_random_intercept_glmm(x_glmm, y_vec, groups, l2_pen=2.0)
        res_topo = fit_random_intercept_glmm(x_12, y_vec, groups, l2_pen=2.0)
        res_vol = fit_random_intercept_glmm(log_l, y_vec, groups, l2_pen=2.0)
        res_m["R2_m_topo"] = float(res_topo["R2_m"])
        res_m["R2_m_vol"] = float(res_vol["R2_m"])
        res_m["delta_R2_m"] = float(res_m["R2_m"] - res_vol["R2_m"])
        res_m["q_family_12"] = bh_fdr(res_m["p"][:12]).tolist()
        rq2_models[tgt] = res_m
        raw_p_all.extend(res_m["p"][:12])

    q_global = bh_fdr(raw_p_all)
    mode_p = [p for m in MODES_14 for p in rq2_models[f"mode_{m}"]["p"][:12]]
    q_mode_global = bh_fdr(mode_p)

    idx_g, idx_mg = 0, 0
    for tgt in targets_rq2:
        rq2_models[tgt]["q_global_12"] = q_global[idx_g : idx_g + 12].tolist()
        idx_g += 12
        if tgt.startswith("mode_"):
            rq2_models[tgt]["q_mode_global_12"] = q_mode_global[idx_mg : idx_mg + 12].tolist()
            idx_mg += 12

    df_clean = df[df["is_unique_nonempty"] == 1].copy().reset_index(drop=True)
    df_sub, _ = train_test_split(
        df_clean,
        train_size=matched_size,
        stratify=df_clean["macro_class"].values,
        random_state=random_state,
    )
    df_sub = df_sub.reset_index(drop=True)
    x_sub_12 = StandardScaler().fit_transform(df_sub[feat_cols_at].values)
    x_sub_vol = StandardScaler().fit_transform(np.log1p(df_sub[["L_AT"]].values))
    x_sub = np.hstack([x_sub_12, x_sub_vol])
    groups_sub = df_sub["mas_name"].values
    rq2_matched: Dict[str, Any] = {}
    for tgt in ["any_failure", "cat_1", "cat_2", "cat_3"]:
        y_sub = df_sub[tgt].values.astype(float)
        res_s = fit_random_intercept_glmm(x_sub, y_sub, groups_sub, l2_pen=2.0)
        res_s_topo = fit_random_intercept_glmm(x_sub_12, y_sub, groups_sub, l2_pen=2.0)
        res_s_vol = fit_random_intercept_glmm(x_sub_vol, y_sub, groups_sub, l2_pen=2.0)
        rq2_matched[tgt] = {
            "R2_m": float(res_s["R2_m"]),
            "R2_c": float(res_s["R2_c"]),
            "R2_m_topo": float(res_s_topo["R2_m"]),
            "R2_m_vol": float(res_s_vol["R2_m"]),
            "delta_R2_m": float(res_s["R2_m"] - res_s_vol["R2_m"]),
            "var_f": float(res_s["var_f"]),
            "var_u": float(res_s["var_u"]),
        }

    return rq2_models, rq2_matched
