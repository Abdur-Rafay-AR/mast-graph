#!/usr/bin/env python3
"""Tier 1 Novelty Extensions for MAST-Graph (zero-API, reproducible offline experiments).

Experiments:
1. Early-Prefix / Anytime Failure Forecasting (25%, 33%, 50%, 75%, 100% of trace)
   + Disjoint Temporal Tertile Divergence (G_early -> G_mid -> G_late).
2. Topological Amplification of Multi-Category Cascades (GLMM + 5-fold CV on
   failing traces: isolated single-category vs multi-category / triple cascades).
3. Stronger Baselines:
   - G1: Spectral Laplacian & Directed Motif Invariants on G_AT
   - G2: 2-Layer PyTorch Message-Passing GNN (GIN-style) on G_AT
   - B3: Multi-Scale Word (1-2 gram) + Char-wb (3-5 gram) SVD-128 Neural Text MLP (fold-local)
   - M3 + Multi-Scale Text Multimodal Classifier (fold-local SVD)
4. Confidence-Routed Hybrid Triage Pareto Curve (MAST-Graph -> Text/Semantic tier).
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
from scipy import stats
from scipy.optimize import minimize
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mast_graph.constants import METRIC_NAMES, MODES_14  # noqa: E402
from mast_graph.metrics import compute_12_metrics  # noqa: E402
from mast_graph.parsers import Event, parse_trace_events  # noqa: E402


def bh_fdr(pvals: Any) -> np.ndarray:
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


def fit_random_intercept_glmm(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    l2_pen: float = 2.0,
) -> Dict[str, Any]:
    """Identical pure-NumPy/SciPy Binomial GLMM matching mast_graph/stats_glmm.py."""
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
    }


def _tune_threshold(y_true: np.ndarray, probs: np.ndarray, grid: np.ndarray) -> float:
    return float(
        max(grid, key=lambda th: f1_score(y_true, (probs >= th).astype(int), zero_division=0))
    )


def eval_binary_matrix_cv(
    x_mat: np.ndarray,
    y_mat: np.ndarray,
    y_strat: np.ndarray,
    linear: bool = False,
    th_grid: np.ndarray | None = None,
    n_splits: int = 5,
    random_state: int = 42,
    seed_offset: int = 42,
    fold_append: List[Tuple[np.ndarray, np.ndarray]] | None = None,
) -> Dict[str, Any]:
    if th_grid is None:
        th_grid = np.linspace(0.20, 0.75, 23)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_f1s, fold_aucs = [], []
    oof_probs = np.zeros_like(y_mat, dtype=float)
    oof_preds = np.zeros_like(y_mat, dtype=int)
    oof_ths = np.zeros_like(y_mat, dtype=float)

    t0 = time.perf_counter()
    for fold_i, (tr, te) in enumerate(skf.split(x_mat, y_strat)):
        x_tr_raw = np.hstack([x_mat[tr], fold_append[fold_i][0]]) if fold_append is not None else x_mat[tr]
        x_te_raw = np.hstack([x_mat[te], fold_append[fold_i][1]]) if fold_append is not None else x_mat[te]
        if linear:
            sc = StandardScaler()
            x_tr, x_te = sc.fit_transform(x_tr_raw), sc.transform(x_te_raw)
        else:
            x_tr, x_te = x_tr_raw, x_te_raw

        col_f1s, col_aucs = [], []
        for col_i in range(y_mat.shape[1]):
            if len(np.unique(y_mat[tr, col_i])) < 2 or len(np.unique(y_mat[te, col_i])) < 2:
                continue
            if linear:
                clf = LogisticRegression(
                    C=1.0, class_weight="balanced", max_iter=400, random_state=seed_offset + col_i
                )
                clf.fit(x_tr, y_mat[tr, col_i])
                p_te = clf.predict_proba(x_te)[:, 1]
                best_th = 0.5
            else:
                clf = RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,
                    class_weight="balanced_subsample",
                    random_state=seed_offset + col_i,
                    n_jobs=1,
                )
                clf.fit(x_tr, y_mat[tr, col_i])
                p_te = clf.predict_proba(x_te)[:, 1]
                p_tr = clf.predict_proba(x_tr)[:, 1]
                best_th = _tune_threshold(y_mat[tr, col_i], p_tr, th_grid)

            pred_bin = (p_te >= best_th).astype(int)
            oof_probs[te, col_i] = p_te
            oof_preds[te, col_i] = pred_bin
            oof_ths[te, col_i] = best_th
            col_f1s.append(f1_score(y_mat[te, col_i], pred_bin, zero_division=0))
            col_aucs.append(roc_auc_score(y_mat[te, col_i], p_te))
        fold_f1s.append(float(np.mean(col_f1s)))
        fold_aucs.append(float(np.mean(col_aucs)))

    ms_per_trace = (time.perf_counter() - t0) * 1000.0 / len(y_mat)
    return {
        "f1_mean": float(np.mean(fold_f1s)),
        "f1_sd": float(np.std(fold_f1s)),
        "auc_mean": float(np.mean(fold_aucs)),
        "auc_sd": float(np.std(fold_aucs)),
        "ms_per_trace": float(ms_per_trace),
        "oof_probs": oof_probs,
        "oof_preds": oof_preds,
        "oof_ths": oof_ths,
    }


def eval_lofog_binary(
    x_mat: np.ndarray,
    mas_names: np.ndarray,
    y_cats: np.ndarray,
    y_modes: np.ndarray,
    linear: bool = False,
) -> Dict[str, Any]:
    uniq_fw = list(dict.fromkeys(mas_names.tolist()))
    cat_f1s, mode_f1s = [], []
    per_fw: Dict[str, Any] = {}
    for fw in uniq_fw:
        te = mas_names == fw
        tr = ~te
        sc = StandardScaler()
        x_tr = sc.fit_transform(x_mat[tr])
        x_te = sc.transform(x_mat[te])

        f1_c = []
        for c_i in range(4):
            if len(np.unique(y_cats[te, c_i])) < 2:
                continue
            clf = (
                LogisticRegression(C=0.5, class_weight="balanced", max_iter=400, random_state=42)
                if linear
                else ExtraTreesClassifier(
                    n_estimators=200, max_depth=6, class_weight="balanced", random_state=42 + c_i, n_jobs=1
                )
            )
            clf.fit(x_tr, y_cats[tr, c_i])
            p_te = clf.predict_proba(x_te)[:, 1]
            p_tr = clf.predict_proba(x_tr)[:, 1]
            bth = _tune_threshold(y_cats[tr, c_i], p_tr, np.linspace(0.25, 0.70, 19))
            f1_c.append(f1_score(y_cats[te, c_i], (p_te >= bth).astype(int), zero_division=0))

        f1_m = []
        for m_i in range(14):
            if len(np.unique(y_modes[tr, m_i])) < 2 or len(np.unique(y_modes[te, m_i])) < 2:
                continue
            clf = (
                LogisticRegression(C=0.5, class_weight="balanced", max_iter=400, random_state=42)
                if linear
                else ExtraTreesClassifier(
                    n_estimators=200, max_depth=6, class_weight="balanced", random_state=100 + m_i, n_jobs=1
                )
            )
            clf.fit(x_tr, y_modes[tr, m_i])
            p_te = clf.predict_proba(x_te)[:, 1]
            p_tr = clf.predict_proba(x_tr)[:, 1]
            bth = _tune_threshold(y_modes[tr, m_i], p_tr, np.linspace(0.20, 0.70, 21))
            f1_m.append(f1_score(y_modes[te, m_i], (p_te >= bth).astype(int), zero_division=0))

        cf1 = float(np.mean(f1_c)) if f1_c else 0.0
        mf1 = float(np.mean(f1_m)) if f1_m else 0.0
        cat_f1s.append(cf1)
        mode_f1s.append(mf1)
        per_fw[fw] = {"n": int(np.sum(te)), "cat_f1": cf1, "mode14_f1": mf1}

    return {
        "lofog_cat_f1_mean": float(np.mean(cat_f1s)),
        "lofog_mode14_f1_mean": float(np.mean(mode_f1s)),
        "per_framework": per_fw,
    }


def load_aligned_corpus() -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    with open(REPO_ROOT / "data" / "mast_graph_features.csv", "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(REPO_ROOT / "data" / "MAD_full_dataset.json", "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    return rows, raw_data


def build_graph_from_events(events: List[Event], decl_roles: set[str]) -> Tuple[nx.DiGraph, List[str]]:
    nodes = set(decl_roles)
    for u, recs, _ in events:
        nodes.add(u)
        nodes.update(recs)
    if len(nodes) < 2:
        nodes = {"Agent_0", "Agent_1"}
    verts = sorted(nodes)
    g = nx.DiGraph()
    g.add_nodes_from(verts)
    for u, recs, _ in events:
        w = 1.0 / max(1, len(recs))
        for v in recs:
            if u == v:
                continue
            if g.has_edge(u, v):
                g[u][v]["weight"] += w
            else:
                g.add_edge(u, v, weight=w)
    return g, verts


def compute_spectral_motif_features(events: List[Event], decl_roles: set[str]) -> np.ndarray:
    """Baseline G1: Spectral Laplacian + directed motif counts on G_AT."""
    g, verts = build_graph_from_events(events, decl_roles)
    n = len(verts)
    undir = g.to_undirected()

    # Normalized Laplacian eigenvalues (padded/summarized to fixed size)
    lap = nx.normalized_laplacian_matrix(undir, weight="weight").toarray()
    eigs = np.sort(np.real(np.linalg.eigvals(lap)))
    eigs = np.clip(eigs, 0.0, 2.0)

    fiedler = float(eigs[1]) if len(eigs) > 1 else 0.0
    lambda_max = float(eigs[-1]) if len(eigs) > 0 else 0.0
    nz_eigs = eigs[eigs > 1e-6]
    if len(nz_eigs) > 0:
        p_eig = nz_eigs / np.sum(nz_eigs)
        spec_ent = float(-np.sum(p_eig * np.log(p_eig + 1e-12)) / max(1.0, math.log(n)))
    else:
        spec_ent = 0.0

    # Top-6 quantile-interpolated Laplacian spectrum
    q_eigs = np.interp(np.linspace(0, 1, 6), np.linspace(0, 1, len(eigs)), eigs)

    # Adjacency spectral radius & asymmetry
    adj = nx.to_numpy_array(g, nodelist=verts, weight="weight")
    tot_w = float(np.sum(adj))
    adj_norm = adj / (tot_w + 1e-9)
    try:
        adj_eigs = np.abs(np.linalg.eigvals(adj_norm))
        spec_rad = float(np.max(adj_eigs)) if len(adj_eigs) else 0.0
    except Exception:
        spec_rad = 0.0
    asym_fro = float(np.linalg.norm(adj_norm - adj_norm.T) / (np.linalg.norm(adj_norm) + 1e-9))

    # Directed motifs: 2-cycles (mutual), 3-cycles, transitive triads, triangles
    bin_adj = (adj > 0).astype(float)
    mutual_pairs = float(np.sum(bin_adj * bin_adj.T) / 2.0)
    possible_pairs = max(1.0, n * (n - 1) / 2.0)
    mutual_rate = mutual_pairs / possible_pairs

    a2 = bin_adj @ bin_adj
    a3 = a2 @ bin_adj
    three_cycles = float(np.trace(a3) / 3.0)
    trans_triads = float(np.sum(a2 * bin_adj))
    norm_tri = max(1.0, n * (n - 1) * (n - 2) / 6.0)

    undir_bin = ((bin_adj + bin_adj.T) > 0).astype(float)
    triangles = float(np.trace(undir_bin @ undir_bin @ undir_bin) / 6.0)
    clustering = float(nx.average_clustering(undir, weight="weight")) if n >= 3 else 0.0

    return np.concatenate([
        q_eigs,
        [fiedler, lambda_max, spec_ent, spec_rad, asym_fro, mutual_rate,
         three_cycles / norm_tri, trans_triads / norm_tri, triangles / norm_tri, clustering]
    ])


def run_experiment_1_early_prefix_and_tertiles(
    rows: List[Dict[str, str]],
    parsed_cache: List[Tuple[List[Event], List[Event], set[str]]],
    y_cats: np.ndarray,
    y_modes: np.ndarray,
    y_strat: np.ndarray,
) -> Dict[str, Any]:
    print("[Exp 1] Running Early-Prefix / Anytime Failure Forecasting + Temporal Tertile Divergence...")
    fracs = [0.25, 0.33, 0.50, 0.75, 1.00]
    prefix_results: Dict[str, Any] = {}

    for frac in fracs:
        x_m3_p = []
        x_b1_p = []
        x_b1_5_p = []
        for (e_a, e_at, decl) in parsed_cache:
            k_a = max(1, int(round(frac * len(e_a)))) if e_a else 0
            k_at = max(1, int(round(frac * len(e_at)))) if e_at else 0
            sub_a = e_a[:k_a]
            sub_at = e_at[:k_at]
            sub_at_e = sub_at[: max(1, len(sub_at) // 3)] if sub_at else []

            ma = compute_12_metrics(sub_a, decl, normalize_broadcast=True)
            mat = compute_12_metrics(sub_at, decl, normalize_broadcast=True)
            mate = compute_12_metrics(sub_at_e, decl, normalize_broadcast=True)

            tok_sum = sum(t for _, _, t in sub_at)
            v1 = [ma[k] for k in METRIC_NAMES]
            v2 = [mat[k] for k in METRIC_NAMES] + [mat[k] - mate[k] for k in METRIC_NAMES]
            vol = np.log1p([ma["n_events"], ma["n_nodes"], mat["n_events"], mat["n_nodes"], tok_sum])
            x_m3_p.append(np.concatenate([vol, v1, v2, [ma["n_edges_simple"], mat["n_edges_simple"]]]))
            x_b1_p.append(np.log1p([ma["n_events"], ma["n_nodes"], mat["n_events"], mat["n_nodes"]]))
            x_b1_5_p.append(vol)

        x_m3_arr = np.asarray(x_m3_p, dtype=float)
        x_b1_arr = np.asarray(x_b1_p, dtype=float)
        x_b1_5_arr = np.asarray(x_b1_5_p, dtype=float)

        res_cat = eval_binary_matrix_cv(x_m3_arr, y_cats, y_strat, linear=False, th_grid=np.linspace(0.20, 0.75, 23), seed_offset=42)
        res_mode = eval_binary_matrix_cv(x_m3_arr, y_modes, y_strat, linear=False, th_grid=np.linspace(0.15, 0.75, 25), seed_offset=100)
        res_b1_cat = eval_binary_matrix_cv(x_b1_arr, y_cats, y_strat, linear=True, seed_offset=42)
        res_b1_4_rf = eval_binary_matrix_cv(x_b1_arr, y_cats, y_strat, linear=False, th_grid=np.linspace(0.20, 0.75, 23), seed_offset=42)
        res_b1_5_rf = eval_binary_matrix_cv(x_b1_5_arr, y_cats, y_strat, linear=False, th_grid=np.linspace(0.20, 0.75, 23), seed_offset=42)

        key = f"{int(round(frac * 100))}pct"
        prefix_results[key] = {
            "fraction": frac,
            "m3_cat_f1": res_cat["f1_mean"],
            "m3_cat_f1_sd": res_cat["f1_sd"],
            "m3_cat_auc": res_cat["auc_mean"],
            "m3_cat_auc_sd": res_cat["auc_sd"],
            "m3_mode14_f1": res_mode["f1_mean"],
            "m3_mode14_auc": res_mode["auc_mean"],
            "b1_cat_f1": res_b1_cat["f1_mean"],
            "b1_cat_auc": res_b1_cat["auc_mean"],
            "b1_4_rf_cat_f1": res_b1_4_rf["f1_mean"],
            "b1_4_rf_cat_auc": res_b1_4_rf["auc_mean"],
            "b1_5_rf_cat_f1": res_b1_5_rf["f1_mean"],
            "delta_vs_b1_f1": res_cat["f1_mean"] - res_b1_cat["f1_mean"],
            "delta_vs_b1_4_rf_f1": res_cat["f1_mean"] - res_b1_4_rf["f1_mean"],
        }
        print(
            f"  Prefix {key:5s}: M3 Cat F1={res_cat['f1_mean']:.3f} (AUC={res_cat['auc_mean']:.3f}), "
            f"Mode14 F1={res_mode['f1_mean']:.3f}, B1 Cat F1={res_b1_cat['f1_mean']:.3f}"
        )

    # Disjoint Temporal Tertiles (G_early, G_mid, G_late)
    tertile_names = ["early", "mid", "late"]
    tertile_vals: Dict[str, Dict[str, List[float]]] = {
        t: {m: [] for m in METRIC_NAMES} for t in tertile_names
    }
    succ_mask = np.array([int(r["success"]) == 1 for r in rows])

    for (_, e_at, decl) in parsed_cache:
        n_ev = len(e_at)
        i1 = max(1, n_ev // 3)
        i2 = max(i1 + 1, (2 * n_ev) // 3) if n_ev >= 3 else n_ev
        slices = {
            "early": e_at[:i1] if n_ev else [],
            "mid": e_at[i1:i2] if n_ev >= 2 else e_at,
            "late": e_at[i2:] if n_ev >= 3 else e_at,
        }
        for t in tertile_names:
            mt = compute_12_metrics(slices[t], decl, normalize_broadcast=True)
            for m in METRIC_NAMES:
                tertile_vals[t][m].append(mt[m])

    tertile_stats: Dict[str, Any] = {}
    all_p = []
    order_keys = []
    for t in tertile_names:
        tertile_stats[t] = {}
        for m in METRIC_NAMES:
            arr = np.asarray(tertile_vals[t][m], dtype=float)
            s_vals = arr[succ_mask]
            f_vals = arr[~succ_mask]
            u_stat, p_val = stats.mannwhitneyu(f_vals, s_vals, alternative="two-sided")
            r_rb = float(1.0 - (2.0 * u_stat) / (len(f_vals) * len(s_vals)))
            tertile_stats[t][m] = {
                "succ_mean": float(np.mean(s_vals)),
                "fail_mean": float(np.mean(f_vals)),
                "r_rb_fail_vs_succ": r_rb,
                "p": float(p_val),
            }
            all_p.append(float(p_val))
            order_keys.append((t, m))
    q_all = bh_fdr(all_p)
    for idx, (t, m) in enumerate(order_keys):
        tertile_stats[t][m]["q_fdr"] = float(q_all[idx])

    return {
        "anytime_prefix_cv": prefix_results,
        "disjoint_tertiles": tertile_stats,
    }


def run_experiment_2_cascade_amplification(rows: List[Dict[str, str]]) -> Dict[str, Any]:
    print("[Exp 2] Running Multi-Category Cascade Amplification GLMM + Classification...")
    fail_rows = [r for r in rows if int(r["any_failure"]) == 1]
    n_cats = np.array([int(r["cat_1"]) + int(r["cat_2"]) + int(r["cat_3"]) for r in fail_rows])
    total_modes = np.array([int(r["total_modes"]) for r in fail_rows])

    y_multi = (n_cats >= 2).astype(float)      # 928 vs 309
    y_triple = (n_cats == 3).astype(float)     # 572 vs 665
    y_severe = (total_modes >= 4).astype(float)

    x_12 = np.array([[float(r[f"{k}_AT"]) for k in METRIC_NAMES] for r in fail_rows])
    x_12_z = StandardScaler().fit_transform(x_12)
    log_l_z = StandardScaler().fit_transform(np.log1p([[float(r["L_AT"])] for r in fail_rows]))
    x_glmm = np.hstack([x_12_z, log_l_z])
    groups = np.array([r["mas_name"] for r in fail_rows])

    targets = {
        "multi_cat_ge2": y_multi,
        "triple_cat_eq3": y_triple,
        "high_mode_burden_ge4": y_severe,
    }
    glmm_res: Dict[str, Any] = {}
    for tname, y_vec in targets.items():
        fit = fit_random_intercept_glmm(x_glmm, y_vec, groups, l2_pen=2.0)
        fit_topo = fit_random_intercept_glmm(x_12_z, y_vec, groups, l2_pen=2.0)
        fit_vol = fit_random_intercept_glmm(log_l_z, y_vec, groups, l2_pen=2.0)
        q_fam = bh_fdr(fit["p"][:12]).tolist()
        sig_metrics = []
        for i, m in enumerate(METRIC_NAMES):
            if q_fam[i] < 0.05:
                sig_metrics.append({
                    "metric": m,
                    "beta": fit["beta"][i],
                    "se": fit["se"][i],
                    "p": fit["p"][i],
                    "q_fdr": q_fam[i],
                })
        glmm_res[tname] = {
            "n_pos": int(np.sum(y_vec)),
            "n_neg": int(len(y_vec) - np.sum(y_vec)),
            "R2_m": fit["R2_m"],
            "R2_c": fit["R2_c"],
            "R2_m_topo": fit_topo["R2_m"],
            "R2_m_vol": fit_vol["R2_m"],
            "delta_R2_m": fit["R2_m"] - fit_vol["R2_m"],
            "log_L_beta": fit["beta"][12],
            "log_L_p": fit["p"][12],
            "significant_metrics": sig_metrics,
            "all_betas": {m: fit["beta"][i] for i, m in enumerate(METRIC_NAMES)},
            "all_q": {m: q_fam[i] for i, m in enumerate(METRIC_NAMES)},
        }
        print(
            f"  GLMM {tname:22s}: R2_m={fit['R2_m']:.3f}, R2_c={fit['R2_c']:.3f}, "
            f"sig={[(s['metric'], round(s['beta'], 2), round(s['q_fdr'], 4)) for s in sig_metrics]}"
        )

    # 5-fold CV classifying multi_cat_ge2 and triple_cat_eq3 among failed traces
    x_m1 = np.array([[float(r[f"{k}_A"]) for k in METRIC_NAMES] for r in fail_rows])
    x_m2 = np.array([
        [float(r[f"{k}_AT"]) for k in METRIC_NAMES] + [float(r[f"{k}_delta"]) for k in METRIC_NAMES]
        for r in fail_rows
    ])
    vol = np.log1p([[float(r[c]) for c in ("L_A", "V_A", "L_AT", "V_AT", "char_len", "word_len")] for r in fail_rows])
    edges = np.array([[float(r["E_A_simple"]), float(r["E_AT_simple"])] for r in fail_rows])
    x_m3 = np.hstack([vol, x_m1, x_m2, edges])
    x_b1 = np.log1p([[float(r["L_A"]), float(r["V_A"])] for r in fail_rows])

    y_casc = np.column_stack([y_multi.astype(int), y_triple.astype(int)])
    res_b1 = eval_binary_matrix_cv(x_b1, y_casc, n_cats, linear=True)
    res_b1_2_rf = eval_binary_matrix_cv(x_b1, y_casc, n_cats, linear=False)
    res_b1_6_rf = eval_binary_matrix_cv(vol, y_casc, n_cats, linear=False)
    res_m3 = eval_binary_matrix_cv(x_m3, y_casc, n_cats, linear=False)

    # Individual AUROC/F1 per target
    per_target_cv = {}
    for idx, tname in enumerate(["multi_cat_ge2", "triple_cat_eq3"]):
        per_target_cv[tname] = {
            "b1_f1": float(f1_score(y_casc[:, idx], res_b1["oof_preds"][:, idx], zero_division=0)),
            "b1_auc": float(roc_auc_score(y_casc[:, idx], res_b1["oof_probs"][:, idx])),
            "b1_2_rf_f1": float(f1_score(y_casc[:, idx], res_b1_2_rf["oof_preds"][:, idx], zero_division=0)),
            "b1_2_rf_auc": float(roc_auc_score(y_casc[:, idx], res_b1_2_rf["oof_probs"][:, idx])),
            "b1_6_rf_f1": float(f1_score(y_casc[:, idx], res_b1_6_rf["oof_preds"][:, idx], zero_division=0)),
            "b1_6_rf_auc": float(roc_auc_score(y_casc[:, idx], res_b1_6_rf["oof_probs"][:, idx])),
            "m3_f1": float(f1_score(y_casc[:, idx], res_m3["oof_preds"][:, idx], zero_division=0)),
            "m3_auc": float(roc_auc_score(y_casc[:, idx], res_m3["oof_probs"][:, idx])),
        }
    print(f"  Cascade CV (M3 vs B1): {per_target_cv}")

    return {
        "n_failing": len(fail_rows),
        "counts_by_n_cats": {
            "1": int(np.sum(n_cats == 1)),
            "2": int(np.sum(n_cats == 2)),
            "3": int(np.sum(n_cats == 3)),
        },
        "glmm": glmm_res,
        "cv_cascade_detection": per_target_cv,
    }


class SimpleGINClassifier(nn.Module):
    """Compact 2-layer batched message-passing GNN operating strictly on G_AT adjacency & structural node features."""

    def __init__(self, in_dim: int, hidden: int = 32, out_dim: int = 4) -> None:
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden)
        self.mlp1 = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.mlp2 = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.eps1 = nn.Parameter(torch.tensor(0.1))
        self.eps2 = nn.Parameter(torch.tensor(0.1))
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x_pad: torch.Tensor, a_pad: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x_pad: (B, N, D), a_pad: (B, N, N), mask: (B, N, 1)
        h = torch.relu(self.lin_in(x_pad)) * mask
        h1 = torch.relu(self.mlp1((1.0 + self.eps1) * h + torch.bmm(a_pad, h))) * mask + h
        h2 = torch.relu(self.mlp2((1.0 + self.eps2) * h1 + torch.bmm(a_pad, h1))) * mask + h1
        denom = torch.clamp(mask.sum(dim=1), min=1.0)
        g_mean = h2.sum(dim=1) / denom
        h2_masked = h2.masked_fill(mask == 0, -1e9)
        g_max = h2_masked.max(dim=1).values
        return self.head(torch.cat([g_mean, g_max], dim=1))


def prepare_gnn_graphs(parsed_cache: List[Tuple[List[Event], List[Event], set[str]]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raw_nf, raw_adj = [], []
    max_n = 2
    for (_, e_at, decl) in parsed_cache:
        g, verts = build_graph_from_events(e_at, decl)
        n = len(verts)
        max_n = max(max_n, n)
        adj = nx.to_numpy_array(g, nodelist=verts, weight="weight")
        tot = float(np.sum(adj)) + 1e-6
        a_norm = (adj + adj.T) / tot
        row_sum = np.sum(a_norm, axis=1, keepdims=True) + 1e-6
        a_norm = a_norm / row_sum

        s_out = np.sum(adj, axis=1) / tot
        s_in = np.sum(adj, axis=0) / tot
        d_out = np.sum(adj > 0, axis=1) / max(1.0, n - 1.0)
        d_in = np.sum(adj > 0, axis=0) / max(1.0, n - 1.0)
        is_tool = np.array([1.0 if v.startswith("Tool_") else 0.0 for v in verts])
        log_n = np.full(n, math.log1p(n) / 3.0)
        log_l = np.full(n, math.log1p(len(e_at)) / 6.0)
        feats = np.column_stack([s_out, s_in, d_out, d_in, is_tool, log_n, log_l]).astype(np.float32)
        raw_nf.append(feats)
        raw_adj.append(a_norm.astype(np.float32))

    bsz = len(raw_nf)
    d_in = raw_nf[0].shape[1]
    x_pad = torch.zeros((bsz, max_n, d_in), dtype=torch.float32)
    a_pad = torch.zeros((bsz, max_n, max_n), dtype=torch.float32)
    mask = torch.zeros((bsz, max_n, 1), dtype=torch.float32)
    for i, (xf, af) in enumerate(zip(raw_nf, raw_adj)):
        ni = xf.shape[0]
        x_pad[i, :ni, :] = torch.from_numpy(xf)
        a_pad[i, :ni, :ni] = torch.from_numpy(af)
        mask[i, :ni, 0] = 1.0
    return x_pad, a_pad, mask


def eval_gnn_cv(
    x_pad: torch.Tensor,
    a_pad: torch.Tensor,
    mask: torch.Tensor,
    y_mat: np.ndarray,
    y_strat: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
    epochs: int = 40,
) -> Dict[str, Any]:
    torch.manual_seed(random_state)
    np.random.seed(random_state)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_f1s, fold_aucs = [], []
    oof_probs = np.zeros_like(y_mat, dtype=float)

    t0 = time.perf_counter()
    for fold_i, (tr, te) in enumerate(skf.split(np.zeros(len(y_mat)), y_strat)):
        torch.manual_seed(random_state + fold_i)
        model = SimpleGINClassifier(in_dim=x_pad.shape[2], hidden=32, out_dim=y_mat.shape[1])
        pos_cnt = np.sum(y_mat[tr], axis=0)
        neg_cnt = len(tr) - pos_cnt
        pos_w = torch.tensor(np.clip(neg_cnt / np.maximum(1.0, pos_cnt), 0.2, 10.0), dtype=torch.float32)
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt = torch.optim.Adam(model.parameters(), lr=4e-3, weight_decay=1e-4)

        tr_t = torch.tensor(tr, dtype=torch.long)
        te_t = torch.tensor(te, dtype=torch.long)
        y_tr_t = torch.tensor(y_mat[tr], dtype=torch.float32)

        model.train()
        for ep in range(epochs):
            perm = torch.randperm(len(tr_t))
            for start in range(0, len(tr_t), 128):
                b_local = perm[start : start + 128]
                b_ids = tr_t[b_local]
                opt.zero_grad()
                logits = model(x_pad[b_ids], a_pad[b_ids], mask[b_ids])
                loss = crit(logits, y_tr_t[b_local])
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            tr_probs = torch.sigmoid(model(x_pad[tr_t], a_pad[tr_t], mask[tr_t])).numpy()
            te_probs = torch.sigmoid(model(x_pad[te_t], a_pad[te_t], mask[te_t])).numpy()
        oof_probs[te] = te_probs

        col_f1s, col_aucs = [], []
        for c_i in range(y_mat.shape[1]):
            if len(np.unique(y_mat[tr, c_i])) < 2 or len(np.unique(y_mat[te, c_i])) < 2:
                continue
            bth = _tune_threshold(y_mat[tr, c_i], tr_probs[:, c_i], np.linspace(0.20, 0.75, 23))
            col_f1s.append(f1_score(y_mat[te, c_i], (te_probs[:, c_i] >= bth).astype(int), zero_division=0))
            col_aucs.append(roc_auc_score(y_mat[te, c_i], te_probs[:, c_i]))
        fold_f1s.append(float(np.mean(col_f1s)))
        fold_aucs.append(float(np.mean(col_aucs)))

    ms_per_trace = (time.perf_counter() - t0) * 1000.0 / len(y_mat)
    return {
        "f1_mean": float(np.mean(fold_f1s)),
        "f1_sd": float(np.std(fold_f1s)),
        "auc_mean": float(np.mean(fold_aucs)),
        "auc_sd": float(np.std(fold_aucs)),
        "ms_per_trace_incl_train": float(ms_per_trace),
    }


class NeuralTextMLP(nn.Module):
    """2-layer PyTorch MLP over multi-scale SVD text features."""

    def __init__(self, in_dim: int, hidden: int = 128, out_dim: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden // 2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def eval_neural_mlp_cv(
    x_mat: np.ndarray,
    y_mat: np.ndarray,
    y_strat: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
    epochs: int = 45,
    fold_override: List[Tuple[np.ndarray, np.ndarray]] | None = None,
) -> Dict[str, Any]:
    torch.manual_seed(random_state)
    np.random.seed(random_state)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_f1s, fold_aucs = [], []
    oof_probs = np.zeros_like(y_mat, dtype=float)
    oof_preds = np.zeros_like(y_mat, dtype=int)

    t0 = time.perf_counter()
    for fold_i, (tr, te) in enumerate(skf.split(x_mat, y_strat)):
        torch.manual_seed(random_state + fold_i)
        x_tr_raw = fold_override[fold_i][0] if fold_override is not None else x_mat[tr]
        x_te_raw = fold_override[fold_i][1] if fold_override is not None else x_mat[te]
        sc = StandardScaler()
        x_tr = torch.tensor(sc.fit_transform(x_tr_raw), dtype=torch.float32)
        x_te = torch.tensor(sc.transform(x_te_raw), dtype=torch.float32)
        y_tr_t = torch.tensor(y_mat[tr], dtype=torch.float32)

        model = NeuralTextMLP(in_dim=x_tr_raw.shape[1], hidden=128, out_dim=y_mat.shape[1])
        pos_cnt = np.sum(y_mat[tr], axis=0)
        neg_cnt = len(tr) - pos_cnt
        pos_w = torch.tensor(np.clip(neg_cnt / np.maximum(1.0, pos_cnt), 0.2, 10.0), dtype=torch.float32)
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)

        model.train()
        for _ in range(epochs):
            perm = torch.randperm(len(x_tr))
            for start in range(0, len(x_tr), 128):
                b = perm[start : start + 128]
                if len(b) < 2:
                    continue
                opt.zero_grad()
                loss = crit(model(x_tr[b]), y_tr_t[b])
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            tr_probs = torch.sigmoid(model(x_tr)).numpy()
            te_probs = torch.sigmoid(model(x_te)).numpy()
        oof_probs[te] = te_probs

        col_f1s, col_aucs = [], []
        for c_i in range(y_mat.shape[1]):
            if len(np.unique(y_mat[tr, c_i])) < 2 or len(np.unique(y_mat[te, c_i])) < 2:
                continue
            bth = _tune_threshold(y_mat[tr, c_i], tr_probs[:, c_i], np.linspace(0.20, 0.75, 23))
            pred_b = (te_probs[:, c_i] >= bth).astype(int)
            oof_preds[te, c_i] = pred_b
            col_f1s.append(f1_score(y_mat[te, c_i], pred_b, zero_division=0))
            col_aucs.append(roc_auc_score(y_mat[te, c_i], te_probs[:, c_i]))
        fold_f1s.append(float(np.mean(col_f1s)))
        fold_aucs.append(float(np.mean(col_aucs)))

    ms_per_trace = (time.perf_counter() - t0) * 1000.0 / len(y_mat)
    return {
        "f1_mean": float(np.mean(fold_f1s)),
        "f1_sd": float(np.std(fold_f1s)),
        "auc_mean": float(np.mean(fold_aucs)),
        "auc_sd": float(np.std(fold_aucs)),
        "ms_per_trace": float(ms_per_trace),
        "oof_probs": oof_probs,
        "oof_preds": oof_preds,
    }


def eval_gnn_lofog(
    x_pad: torch.Tensor,
    a_pad: torch.Tensor,
    mask: torch.Tensor,
    mas_names: np.ndarray,
    y_cats: np.ndarray,
    epochs: int = 40,
) -> Dict[str, Any]:
    uniq_fw = list(dict.fromkeys(mas_names.tolist()))
    cat_f1s = []
    per_fw: Dict[str, Any] = {}
    for fw_i, fw in enumerate(uniq_fw):
        te = np.where(mas_names == fw)[0]
        tr = np.where(mas_names != fw)[0]
        torch.manual_seed(42 + fw_i)
        model = SimpleGINClassifier(in_dim=x_pad.shape[2], hidden=32, out_dim=4)
        pos_cnt = np.sum(y_cats[tr], axis=0)
        neg_cnt = len(tr) - pos_cnt
        pos_w = torch.tensor(np.clip(neg_cnt / np.maximum(1.0, pos_cnt), 0.2, 10.0), dtype=torch.float32)
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt = torch.optim.Adam(model.parameters(), lr=4e-3, weight_decay=1e-4)

        tr_t = torch.tensor(tr, dtype=torch.long)
        te_t = torch.tensor(te, dtype=torch.long)
        y_tr_t = torch.tensor(y_cats[tr], dtype=torch.float32)
        model.train()
        for _ in range(epochs):
            perm = torch.randperm(len(tr_t))
            for start in range(0, len(tr_t), 128):
                b_local = perm[start : start + 128]
                b_ids = tr_t[b_local]
                opt.zero_grad()
                loss = crit(model(x_pad[b_ids], a_pad[b_ids], mask[b_ids]), y_tr_t[b_local])
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            tr_probs = torch.sigmoid(model(x_pad[tr_t], a_pad[tr_t], mask[tr_t])).numpy()
            te_probs = torch.sigmoid(model(x_pad[te_t], a_pad[te_t], mask[te_t])).numpy()

        f1_c = []
        for c_i in range(4):
            if len(np.unique(y_cats[te, c_i])) < 2:
                continue
            bth = _tune_threshold(y_cats[tr, c_i], tr_probs[:, c_i], np.linspace(0.25, 0.70, 19))
            f1_c.append(f1_score(y_cats[te, c_i], (te_probs[:, c_i] >= bth).astype(int), zero_division=0))
        cf1 = float(np.mean(f1_c)) if f1_c else 0.0
        cat_f1s.append(cf1)
        per_fw[fw] = {"n": len(te), "cat_f1": cf1}
    return {"lofog_cat_f1_mean": float(np.mean(cat_f1s)), "per_framework": per_fw}


def build_fold_text_caches(
    raw_texts: List[str],
    y_strat: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Tuple[np.ndarray, np.ndarray]]]:
    """Fit TF-IDF and multi-scale word+char SVD strictly inside each training fold."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds_b2: List[Tuple[np.ndarray, np.ndarray]] = []
    folds_b3: List[Tuple[np.ndarray, np.ndarray]] = []
    for tr, te in skf.split(np.zeros(len(raw_texts)), y_strat):
        tr_txt = [raw_texts[i] for i in tr]
        te_txt = [raw_texts[i] for i in te]

        t_vec = TfidfVectorizer(max_features=1000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        svd_b2 = TruncatedSVD(n_components=50, random_state=random_state)
        xb2_tr = svd_b2.fit_transform(t_vec.fit_transform(tr_txt))
        xb2_te = svd_b2.transform(t_vec.transform(te_txt))
        folds_b2.append((xb2_tr, xb2_te))

        w_vec = TfidfVectorizer(max_features=2500, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        c_vec = TfidfVectorizer(max_features=2500, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        svd_w = TruncatedSVD(n_components=64, random_state=random_state)
        svd_c = TruncatedSVD(n_components=64, random_state=random_state)
        xw_tr = svd_w.fit_transform(w_vec.fit_transform(tr_txt))
        xw_te = svd_w.transform(w_vec.transform(te_txt))
        xc_tr = svd_c.fit_transform(c_vec.fit_transform(tr_txt))
        xc_te = svd_c.transform(c_vec.transform(te_txt))
        folds_b3.append((np.hstack([xw_tr, xc_tr]), np.hstack([xw_te, xc_te])))
    return folds_b2, folds_b3


def build_multiscale_text_features(raw_texts: List[str]) -> np.ndarray:
    """Multi-scale Word (1-2 gram) + Char-wb (3-5 gram) SVD-128 features (offline-safe)."""
    w_vec = TfidfVectorizer(max_features=2500, ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
    c_vec = TfidfVectorizer(max_features=2500, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    xw = TruncatedSVD(n_components=64, random_state=42).fit_transform(w_vec.fit_transform(raw_texts))
    xc = TruncatedSVD(n_components=64, random_state=42).fit_transform(c_vec.fit_transform(raw_texts))
    return np.hstack([xw, xc])


def run_experiment_3_baselines_and_triage(
    rows: List[Dict[str, str]],
    raw_texts: List[str],
    parsed_cache: List[Tuple[List[Event], List[Event], set[str]]],
    y_cats: np.ndarray,
    y_modes: np.ndarray,
    y_strat: np.ndarray,
    mas_names: np.ndarray,
) -> Dict[str, Any]:
    print("[Exp 3] Running Spectral+Motif (G1), PyTorch GNN (G2), Neural Text MLP (B3), and Hybrid Triage...")

    x_m1 = np.array([[float(r[f"{k}_A"]) for k in METRIC_NAMES] for r in rows])
    x_m2 = np.array([
        [float(r[f"{k}_AT"]) for k in METRIC_NAMES] + [float(r[f"{k}_delta"]) for k in METRIC_NAMES]
        for r in rows
    ])
    vol = np.log1p([[float(r[c]) for c in ("L_A", "V_A", "L_AT", "V_AT", "char_len", "word_len")] for r in rows])
    edges = np.array([[float(r["E_A_simple"]), float(r["E_AT_simple"])] for r in rows])
    x_m3 = np.hstack([vol, x_m1, x_m2, edges])

    folds_b2, folds_b3 = build_fold_text_caches(raw_texts, y_strat, n_splits=5, random_state=42)

    # G1: Spectral + Motif
    x_g1 = np.array([compute_spectral_motif_features(e_at, decl) for (_, e_at, decl) in parsed_cache])
    g1_cat = eval_binary_matrix_cv(x_g1, y_cats, y_strat, linear=False)
    g1_mode = eval_binary_matrix_cv(x_g1, y_modes, y_strat, linear=False, th_grid=np.linspace(0.15, 0.75, 25), seed_offset=100)
    g1_lofog = eval_lofog_binary(x_g1, mas_names, y_cats, y_modes, linear=False)
    print(f"  G1 (Spectral+Motif): Cat F1={g1_cat['f1_mean']:.3f} (AUC={g1_cat['auc_mean']:.3f}), Mode14 F1={g1_mode['f1_mean']:.3f}, LOFOG Cat F1={g1_lofog['lofog_cat_f1_mean']:.3f}")

    # G2: PyTorch 2-Layer GNN (batched)
    x_pad, a_pad, g_mask = prepare_gnn_graphs(parsed_cache)
    g2_cat = eval_gnn_cv(x_pad, a_pad, g_mask, y_cats, y_strat, epochs=40)
    g2_mode = eval_gnn_cv(x_pad, a_pad, g_mask, y_modes, y_strat, epochs=40)
    g2_lofog = eval_gnn_lofog(x_pad, a_pad, g_mask, mas_names, y_cats, epochs=40)
    print(f"  G2 (PyTorch 2L GIN): Cat F1={g2_cat['f1_mean']:.3f} (AUC={g2_cat['auc_mean']:.3f}), Mode14 F1={g2_mode['f1_mean']:.3f}, LOFOG Cat F1={g2_lofog['lofog_cat_f1_mean']:.3f}")

    # B3: Multi-scale Word+Char SVD-128 + PyTorch Neural MLP (fold-local SVD for CV)
    x_b3_dummy = np.zeros((len(rows), 128), dtype=float)
    b3_cat = eval_neural_mlp_cv(x_b3_dummy, y_cats, y_strat, epochs=45, fold_override=folds_b3)
    b3_mode = eval_neural_mlp_cv(x_b3_dummy, y_modes, y_strat, epochs=45, fold_override=folds_b3)
    x_b3_lofog = build_multiscale_text_features(raw_texts)
    b3_lofog = eval_lofog_binary(x_b3_lofog, mas_names, y_cats, y_modes, linear=True)
    print(f"  B3 (NeuralText-128): Cat F1={b3_cat['f1_mean']:.3f} (AUC={b3_cat['auc_mean']:.3f}), Mode14 F1={b3_mode['f1_mean']:.3f}, LOFOG Cat F1={b3_lofog['lofog_cat_f1_mean']:.3f}")

    m3n_cat = eval_binary_matrix_cv(x_m3, y_cats, y_strat, linear=False, fold_append=folds_b3)
    m3n_mode = eval_binary_matrix_cv(x_m3, y_modes, y_strat, linear=False, th_grid=np.linspace(0.15, 0.75, 25), seed_offset=100, fold_append=folds_b3)
    print(f"  M3+MultiScaleText:   Cat F1={m3n_cat['f1_mean']:.3f} (AUC={m3n_cat['auc_mean']:.3f}), Mode14 F1={m3n_mode['f1_mean']:.3f}")

    # M3 & M3+TFIDF OOF for Triage Pareto Curve
    m3_cat = eval_binary_matrix_cv(x_m3, y_cats, y_strat, linear=False)
    m3t_cat = eval_binary_matrix_cv(x_m3, y_cats, y_strat, linear=False, fold_append=folds_b2)

    # Confidence-Routed Triage:
    triage_curves: Dict[str, List[Dict[str, float]]] = {}
    for sem_name, sem_res in [("M3_plus_TFIDF", m3t_cat), ("M3_plus_MultiScaleText", m3n_cat)]:
        curve = []
        p_m3 = m3_cat["oof_probs"]
        pred_m3 = m3_cat["oof_preds"]
        th_m3 = np.where(m3_cat["oof_ths"] > 0, m3_cat["oof_ths"], 0.5)
        margin = np.abs(p_m3 - th_m3)
        trace_margin = np.min(margin, axis=1)

        p_sem = sem_res["oof_probs"]
        pred_sem = sem_res["oof_preds"]

        for esc_pct in [0, 10, 20, 30, 40, 50, 75, 100]:
            if esc_pct == 0:
                esc_mask = np.zeros(len(y_cats), dtype=bool)
            elif esc_pct == 100:
                esc_mask = np.ones(len(y_cats), dtype=bool)
            else:
                cutoff = np.percentile(trace_margin, esc_pct)
                esc_mask = trace_margin <= cutoff

            hyb_pred = np.where(esc_mask[:, None], pred_sem, pred_m3)
            hyb_prob = np.where(esc_mask[:, None], p_sem, p_m3)
            cat_f1 = float(np.mean([f1_score(y_cats[:, c], hyb_pred[:, c], zero_division=0) for c in range(4)]))
            cat_auc = float(np.mean([roc_auc_score(y_cats[:, c], hyb_prob[:, c]) for c in range(4)]))
            curve.append({
                "escalated_pct": float(np.mean(esc_mask) * 100.0),
                "cat_f1": cat_f1,
                "cat_auc": cat_auc,
            })
        triage_curves[sem_name] = curve
        print(f"  Triage Curve ({sem_name}): 0%={curve[0]['cat_f1']:.3f} -> 20%={curve[2]['cat_f1']:.3f} -> 30%={curve[3]['cat_f1']:.3f} -> 100%={curve[-1]['cat_f1']:.3f}")

    return {
        "G1_spectral_motif": {
            "cat_f1": g1_cat["f1_mean"],
            "cat_f1_sd": g1_cat["f1_sd"],
            "cat_auc": g1_cat["auc_mean"],
            "mode14_f1": g1_mode["f1_mean"],
            "mode14_auc": g1_mode["auc_mean"],
            "lofog_cat_f1": g1_lofog["lofog_cat_f1_mean"],
        },
        "G2_pytorch_gin": {
            "cat_f1": g2_cat["f1_mean"],
            "cat_f1_sd": g2_cat["f1_sd"],
            "cat_auc": g2_cat["auc_mean"],
            "mode14_f1": g2_mode["f1_mean"],
            "mode14_auc": g2_mode["auc_mean"],
            "lofog_cat_f1": g2_lofog["lofog_cat_f1_mean"],
        },
        "B3_neural_text_mlp128": {
            "cat_f1": b3_cat["f1_mean"],
            "cat_f1_sd": b3_cat["f1_sd"],
            "cat_auc": b3_cat["auc_mean"],
            "mode14_f1": b3_mode["f1_mean"],
            "mode14_auc": b3_mode["auc_mean"],
            "lofog_cat_f1": b3_lofog["lofog_cat_f1_mean"],
        },
        "M3_plus_multiscale_text": {
            "cat_f1": m3n_cat["f1_mean"],
            "cat_f1_sd": m3n_cat["f1_sd"],
            "cat_auc": m3n_cat["auc_mean"],
            "mode14_f1": m3n_mode["f1_mean"],
            "mode14_auc": m3n_mode["auc_mean"],
        },
        "hybrid_triage_pareto": triage_curves,
    }


def run_experiment_4_fixed_horizon_online(
    rows: List[Dict[str, str]],
    parsed_cache: List[Tuple[List[Event], List[Event], set[str]]],
    y_cats: np.ndarray,
    y_strat: np.ndarray,
    mas_names: np.ndarray,
) -> Dict[str, Any]:
    """Strict zero-leak fixed-event online horizons with and without framework controls."""
    from sklearn.preprocessing import OneHotEncoder
    from mast_graph.evaluation import paired_bootstrap_test

    fw_ohe = OneHotEncoder(sparse_output=False).fit_transform(mas_names.reshape(-1, 1))
    specs = [("k_5", 5, False), ("k_5_inflight", 5, True), ("k_10", 10, False)]
    results: Dict[str, Any] = {}
    for label, k, inflight_only in specs:
        mask = np.array([len(e_at) >= k for (_, e_at, _) in parsed_cache]) if inflight_only else None
        x_m1, x_m2, x_m3, x_b12, x_b14, x_b15 = [], [], [], [], [], []
        idxs = []
        for i, (_, e_at, _) in enumerate(parsed_cache):
            if mask is not None and not mask[i]:
                continue
            idxs.append(i)
            sub_at = e_at[:k]
            sub_a = [
                (u, [v for v in recs if not v.startswith("Tool_")], tok)
                for (u, recs, tok) in sub_at
                if not u.startswith("Tool_")
            ]
            sub_a = [(u, recs, tok) for (u, recs, tok) in sub_a if recs]
            sub_at_e = sub_at[: max(1, len(sub_at) // 3)] if sub_at else []
            ma = compute_12_metrics(sub_a, None, normalize_broadcast=True)
            mat = compute_12_metrics(sub_at, None, normalize_broadcast=True)
            mate = compute_12_metrics(sub_at_e, None, normalize_broadcast=True)
            tok_sum = sum(t for _, _, t in sub_at)
            v1 = [ma[m] for m in METRIC_NAMES]
            v2 = [mat[m] for m in METRIC_NAMES] + [mat[m] - mate[m] for m in METRIC_NAMES]
            b12 = np.log1p([ma["n_events"], ma["n_nodes"]])
            b14 = np.log1p([ma["n_events"], ma["n_nodes"], mat["n_events"], mat["n_nodes"]])
            b15 = np.log1p([ma["n_events"], ma["n_nodes"], mat["n_events"], mat["n_nodes"], tok_sum])
            m3 = np.concatenate([b15, v1, v2, [ma["n_edges_simple"], mat["n_edges_simple"]]])
            x_m1.append(v1)
            x_m2.append(v2)
            x_m3.append(m3)
            x_b12.append(b12)
            x_b14.append(b14)
            x_b15.append(b15)

        idx_arr = np.asarray(idxs)
        yc, ys, fw = y_cats[idx_arr], y_strat[idx_arr], fw_ohe[idx_arr]
        xm2, xm3 = np.asarray(x_m2), np.asarray(x_m3)
        xb12, xb14, xb15 = np.asarray(x_b12), np.asarray(x_b14), np.asarray(x_b15)
        tiers = {
            "B1_4": xb14,
            "B1_5": xb15,
            "M2": xm2,
            "M3": xm3,
            "FW_only": fw,
            "FW_B1_2": np.hstack([fw, xb12]),
            "FW_B1_4": np.hstack([fw, xb14]),
            "FW_B1_5": np.hstack([fw, xb15]),
            "FW_M2": np.hstack([fw, xm2]),
            "FW_B1_4_M2": np.hstack([fw, xb14, xm2]),
            "FW_M3": np.hstack([fw, xm3]),
        }
        cv_out = {tname: eval_binary_matrix_cv(xmat, yc, ys, linear=False) for tname, xmat in tiers.items()}
        summary = {
            tname: {
                "cat_f1": res["f1_mean"],
                "cat_f1_sd": res["f1_sd"],
                "cat_auc": res["auc_mean"],
            }
            for tname, res in cv_out.items()
        }
        summary["paired_bootstrap"] = {
            "B1_4_to_M2": paired_bootstrap_test(yc, cv_out["B1_4"]["oof_preds"], cv_out["M2"]["oof_preds"]),
            "FW_B1_4_to_FW_M2": paired_bootstrap_test(yc, cv_out["FW_B1_4"]["oof_preds"], cv_out["FW_M2"]["oof_preds"]),
            "FW_B1_4_to_FW_B1_4_M2": paired_bootstrap_test(yc, cv_out["FW_B1_4"]["oof_preds"], cv_out["FW_B1_4_M2"]["oof_preds"]),
            "FW_B1_5_to_FW_M3": paired_bootstrap_test(yc, cv_out["FW_B1_5"]["oof_preds"], cv_out["FW_M3"]["oof_preds"]),
        }
        results[label] = {"n": len(idx_arr), **summary}
    return results


def main() -> int:
    rows, raw_data = load_aligned_corpus()
    rows = [r for r in rows if int(r["is_unique_nonempty"]) == 1]
    print(f"Loaded {len(rows)} deduplicated unique non-empty traces.")

    raw_texts = [raw_data[int(r["row_idx"])]["trace"]["trajectory"] or "" for r in rows]
    parsed_cache = [
        parse_trace_events(r["mas_name"], raw_texts[i]) for i, r in enumerate(rows)
    ]

    y_cats = np.array([[int(r[c]) for c in ("success", "cat_1", "cat_2", "cat_3")] for r in rows])
    y_modes = np.array([[int(r[f"mode_{m}"]) for m in MODES_14] for r in rows])
    y_strat = np.array([int(r["macro_class"]) for r in rows])
    mas_names = np.array([r["mas_name"] for r in rows])

    exp1 = run_experiment_1_early_prefix_and_tertiles(rows, parsed_cache, y_cats, y_modes, y_strat)
    exp2 = run_experiment_2_cascade_amplification(rows)
    exp3 = run_experiment_3_baselines_and_triage(
        rows, raw_texts, parsed_cache, y_cats, y_modes, y_strat, mas_names
    )
    exp4 = run_experiment_4_fixed_horizon_online(rows, parsed_cache, y_cats, y_strat, mas_names)

    out = {
        "n_unique_eval": len(rows),
        "experiment_1_early_prefix": exp1,
        "experiment_2_cascade_amplification": exp2,
        "experiment_3_baselines_and_triage": exp3,
        "experiment_4_fixed_horizon_online": exp4,
    }
    out_path = REPO_ROOT / "data" / "mast_graph_novelty_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved all Tier 1 novelty results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
