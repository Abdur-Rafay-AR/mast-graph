"""Predictive modeling, LOFOG transfer, few-shot calibration, and ablation benchmarks."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from .constants import METRIC_NAMES, MODES_14
from .metrics import compute_12_metrics
from .parsers import parse_trace_events
from .stats_glmm import wilson_ci


def build_feature_tiers(
    df: pd.DataFrame,
    raw_texts: Optional[List[str]] = None,
    random_state: int = 42,
    include_text: bool = True,
    include_matched_rf: bool = False,
) -> Dict[str, np.ndarray]:
    """Construct feature matrices B0/B1/B2/M1/M2/M3/M3_plus_text (and matched-RF tiers)."""
    x_b1 = np.log1p(df[["L_A", "V_A"]].values)
    x_b1_4 = np.log1p(df[["L_A", "V_A", "L_AT", "V_AT"]].values)
    x_b1_6 = np.log1p(df[["L_A", "V_A", "L_AT", "V_AT", "char_len", "word_len"]].values)
    x_edges = df[["E_A_simple", "E_AT_simple"]].values
    x_m1 = df[[f"{k}_A" for k in METRIC_NAMES]].values
    x_m2 = df[[f"{k}_AT" for k in METRIC_NAMES] + [f"{k}_delta" for k in METRIC_NAMES]].values
    x_m3_gv = np.hstack([x_b1_4, x_m1, x_m2, x_edges])
    x_m3 = np.hstack([x_b1_6, x_m1, x_m2, x_edges])
    out: Dict[str, np.ndarray] = {
        "B0": x_b1,
        "B1": x_b1,
        "M1": x_m1,
        "M2": x_m2,
        "M3": x_m3,
    }
    if include_matched_rf:
        out.update({
            "B1_2_RF": x_b1,
            "B1_4_RF": x_b1_4,
            "B1_6_RF": x_b1_6,
            "M3_graph_vol": x_m3_gv,
        })
    if include_text and raw_texts is not None:
        t_vec = TfidfVectorizer(
            max_features=1000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True
        )
        x_tfidf_sparse = t_vec.fit_transform(raw_texts)
        svd = TruncatedSVD(n_components=50, random_state=random_state)
        x_b2 = svd.fit_transform(x_tfidf_sparse)
        out["B2"] = x_b2
        if include_matched_rf:
            out["B2_RF"] = x_b2
        out["M3_plus_text"] = np.hstack([x_m3, x_b2])
    return out


def compute_metric_ci(
    scores: List[float],
    n_boot: int = 1000,
    random_state: int = 42,
) -> List[float]:
    """Compute a 95% bootstrap confidence interval across fold scores."""
    rng = np.random.RandomState(random_state)
    arr = np.asarray(scores, dtype=float)
    boot_means = [
        np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)
    ]
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return [float(ci_low), float(ci_high)]


def paired_bootstrap_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = 1000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run a paired bootstrap test comparing Macro-F1 of two models on shared predictions."""
    rng = np.random.RandomState(random_state)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        f1_a = f1_score(y_true[idx], pred_a[idx], average="macro", zero_division=0)
        f1_b = f1_score(y_true[idx], pred_b[idx], average="macro", zero_division=0)
        diffs.append(f1_b - f1_a)
    arr = np.asarray(diffs, dtype=float)
    p_val = 2.0 * min(np.mean(arr <= 0), np.mean(arr >= 0))
    ci_low, ci_high = np.percentile(arr, [2.5, 97.5])
    return {
        "mean_diff": float(np.mean(arr)),
        "ci_95": [float(ci_low), float(ci_high)],
        "p_value": float(max(p_val, 1.0 / n_boot)),
    }


def _tune_threshold(y_true: np.ndarray, probs: np.ndarray, grid: np.ndarray) -> float:
    return float(
        max(grid, key=lambda th: f1_score(y_true, (probs >= th).astype(int), zero_division=0))
    )


def _eval_binary_targets_cv(
    x_tr: np.ndarray,
    x_te: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    linear: bool,
    th_grid: np.ndarray,
    seed_offset: int,
) -> Tuple[float, float, np.ndarray]:
    """Evaluate a multi-label binary matrix (4 categories or 14 modes) on one CV fold."""
    f1_list, auc_list = [], []
    preds = np.zeros_like(y_te)
    for col_i in range(y_tr.shape[1]):
        if len(np.unique(y_tr[:, col_i])) < 2 or len(np.unique(y_te[:, col_i])) < 2:
            continue
        if linear:
            clf = LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=300, random_state=seed_offset + col_i
            )
            clf.fit(x_tr, y_tr[:, col_i])
            p_te = clf.predict_proba(x_te)[:, 1]
            pred_bin = (p_te >= 0.5).astype(int)
        else:
            clf = RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                class_weight="balanced_subsample",
                random_state=seed_offset + col_i,
                n_jobs=1,
            )
            clf.fit(x_tr, y_tr[:, col_i])
            p_te = clf.predict_proba(x_te)[:, 1]
            p_tr = clf.predict_proba(x_tr)[:, 1]
            best_th = _tune_threshold(y_tr[:, col_i], p_tr, th_grid)
            pred_bin = (p_te >= best_th).astype(int)
        preds[:, col_i] = pred_bin
        f1_list.append(f1_score(y_te[:, col_i], pred_bin, zero_division=0))
        auc_list.append(roc_auc_score(y_te[:, col_i], p_te))
    return (
        float(np.mean(f1_list)) if f1_list else 0.0,
        float(np.mean(auc_list)) if auc_list else 0.5,
        preds,
    )


_FOLD_TEXT_CACHE: Dict[Tuple[int, bytes, int], Tuple[np.ndarray, np.ndarray]] = {}


def _fit_fold_text_svd(
    raw_texts: List[str],
    tr: np.ndarray,
    te: np.ndarray,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit TF-IDF + TruncatedSVD strictly on training fold indices to avoid text leakage."""
    key = (len(raw_texts), hash(raw_texts[0]) if raw_texts else 0, tr.tobytes(), random_state)
    if key in _FOLD_TEXT_CACHE:
        return _FOLD_TEXT_CACHE[key]
    t_vec = TfidfVectorizer(
        max_features=1000, ngram_range=(1, 2), stop_words="english", sublinear_tf=True
    )
    x_tr_sp = t_vec.fit_transform([raw_texts[i] for i in tr])
    x_te_sp = t_vec.transform([raw_texts[i] for i in te])
    n_comp = min(50, max(1, min(x_tr_sp.shape) - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=random_state)
    res = (svd.fit_transform(x_tr_sp), svd.transform(x_te_sp))
    _FOLD_TEXT_CACHE[key] = res
    return res


def evaluate_cv_tier(
    x_mat: np.ndarray,
    y_cats: np.ndarray,
    y_modes: np.ndarray,
    y_strat: np.ndarray,
    tier_name: str,
    n_splits: int = 5,
    random_state: int = 42,
    groups: Optional[np.ndarray] = None,
    raw_texts: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Evaluate a feature tier under Stratified K-Fold or StratifiedGroupKFold CV."""
    if groups is not None:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = list(splitter.split(x_mat, y_strat, groups))
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        splits = list(splitter.split(x_mat, y_strat))

    t_start = time.perf_counter()
    cat_f1s, cat_aucs, mode_f1s, mode_aucs = [], [], [], []
    oof_cats = np.zeros_like(y_cats)
    oof_modes = np.zeros_like(y_modes)

    for tr, te in splits:
        if tier_name == "B0":
            rng = np.random.RandomState(random_state)
            pred_c = (rng.rand(len(te), 4) < np.mean(y_cats[tr], axis=0)).astype(int)
            pred_m = (rng.rand(len(te), 14) < np.mean(y_modes[tr], axis=0)).astype(int)
            cat_f1s.append(float(f1_score(y_cats[te], pred_c, average="macro", zero_division=0)))
            cat_aucs.append(0.5)
            mode_f1s.append(float(f1_score(y_modes[te], pred_m, average="macro", zero_division=0)))
            mode_aucs.append(0.5)
            oof_cats[te] = pred_c
            oof_modes[te] = pred_m
        else:
            is_linear = tier_name in ("B1", "B2")
            if raw_texts is not None and tier_name in ("B2", "B2_RF"):
                x_tr_raw, x_te_raw = _fit_fold_text_svd(raw_texts, tr, te, random_state=random_state)
                if is_linear:
                    sc = StandardScaler()
                    x_tr, x_te = sc.fit_transform(x_tr_raw), sc.transform(x_te_raw)
                else:
                    x_tr, x_te = x_tr_raw, x_te_raw
            elif raw_texts is not None and tier_name == "M3_plus_text":
                x_tr_txt, x_te_txt = _fit_fold_text_svd(raw_texts, tr, te, random_state=random_state)
                x_m3_base = x_mat[:, :-50] if x_mat.shape[1] > 50 else x_mat
                x_tr = np.hstack([x_m3_base[tr], x_tr_txt])
                x_te = np.hstack([x_m3_base[te], x_te_txt])
            elif is_linear:
                sc = StandardScaler()
                x_tr, x_te = sc.fit_transform(x_mat[tr]), sc.transform(x_mat[te])
            else:
                x_tr, x_te = x_mat[tr], x_mat[te]

            cf1, cauc, pc = _eval_binary_targets_cv(
                x_tr, x_te, y_cats[tr], y_cats[te], is_linear, np.linspace(0.20, 0.75, 23), 42
            )
            mf1, mauc, pm = _eval_binary_targets_cv(
                x_tr, x_te, y_modes[tr], y_modes[te], is_linear, np.linspace(0.15, 0.75, 25), 100
            )
            cat_f1s.append(cf1)
            cat_aucs.append(cauc)
            mode_f1s.append(mf1)
            mode_aucs.append(mauc)
            oof_cats[te] = pc
            oof_modes[te] = pm

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0 / len(y_cats)
    return {
        "cat_f1_mean": float(np.mean(cat_f1s)),
        "cat_f1_sd": float(np.std(cat_f1s)),
        "cat_f1_ci95": compute_metric_ci(cat_f1s),
        "cat_auc_mean": float(np.mean(cat_aucs)),
        "cat_auc_sd": float(np.std(cat_aucs)),
        "cat_auc_ci95": compute_metric_ci(cat_aucs),
        "mode14_f1_mean": float(np.mean(mode_f1s)),
        "mode14_f1_sd": float(np.std(mode_f1s)),
        "mode14_f1_ci95": compute_metric_ci(mode_f1s),
        "mode14_auc_mean": float(np.mean(mode_aucs)),
        "mode14_auc_sd": float(np.std(mode_aucs)),
        "mode14_auc_ci95": compute_metric_ci(mode_aucs),
        "ms_per_trace": float(elapsed_ms),
        "_oof_pred_cats": oof_cats,
        "_oof_pred_modes": oof_modes,
    }


def evaluate_always_yes_baseline(
    y_cats: np.ndarray,
    y_modes: np.ndarray,
    y_strat: np.ndarray,
    mas_names: Optional[np.ndarray] = None,
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Evaluate the trivial always-positive baseline matching the CV and LOFOG protocols.

    Macro-category F1 is defined as the unweighted mean of positive-class binary F1
    scores across the four macro targets (success and Categories 1--3); 14-mode F1 is
    the unweighted mean of positive-class binary F1 scores across active modes.
    """
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cat_f1s, mode_f1s = [], []
    for tr, te in splitter.split(y_cats, y_strat):
        cat_f1s.append(
            float(np.mean([
                f1_score(y_cats[te, j], np.ones(len(te), dtype=int), zero_division=0)
                for j in range(y_cats.shape[1])
                if len(np.unique(y_cats[tr, j])) >= 2 and len(np.unique(y_cats[te, j])) >= 2
            ]))
        )
        mode_f1s.append(
            float(np.mean([
                f1_score(y_modes[te, j], np.ones(len(te), dtype=int), zero_division=0)
                for j in range(y_modes.shape[1])
                if len(np.unique(y_modes[tr, j])) >= 2 and len(np.unique(y_modes[te, j])) >= 2
            ]))
        )
    out: Dict[str, Any] = {
        "cat_f1_mean": float(np.mean(cat_f1s)),
        "cat_f1_sd": float(np.std(cat_f1s)),
        "cat_f1_ci95": compute_metric_ci(cat_f1s, random_state=random_state),
        "cat_auc_mean": 0.5,
        "mode14_f1_mean": float(np.mean(mode_f1s)),
        "mode14_f1_sd": float(np.std(mode_f1s)),
        "mode14_f1_ci95": compute_metric_ci(mode_f1s, random_state=random_state),
        "mode14_auc_mean": 0.5,
    }
    if mas_names is not None:
        lofog_cf = []
        for held_fw in pd.unique(mas_names):
            te = mas_names == held_fw
            fc = [
                f1_score(y_cats[te, j], np.ones(int(np.sum(te)), dtype=int), zero_division=0)
                for j in range(y_cats.shape[1])
                if len(np.unique(y_cats[te, j])) >= 2
            ]
            lofog_cf.append(float(np.mean(fc)) if fc else 0.0)
        out["lofog_cat_f1_mean"] = float(np.mean(lofog_cf))
        out["lofog_cat_f1_sd"] = float(np.std(lofog_cf))
    return out


def evaluate_lofog(
    x_mat: np.ndarray,
    mas_names: np.ndarray,
    y_cats: np.ndarray,
    y_modes: np.ndarray,
    tier_name: str,
) -> Dict[str, Any]:
    """Evaluate Leave-One-Framework-Out Generalization across all 7 frameworks."""
    frameworks = pd.unique(mas_names)
    cat_f1s, cat_aucs, mode_f1s = [], [], []
    per_framework: Dict[str, Any] = {}

    for held_fw in frameworks:
        te = mas_names == held_fw
        tr = ~te
        n_te = int(np.sum(te))
        if tier_name == "B0":
            rng = np.random.RandomState(42)
            pred_cat = (rng.rand(n_te, 4) < np.mean(y_cats[tr], axis=0)).astype(int)
            pred_mode = (rng.rand(n_te, 14) < np.mean(y_modes[tr], axis=0)).astype(int)
            cf1 = float(f1_score(y_cats[te], pred_cat, average="macro", zero_division=0))
            cauc = 0.50
            mf1 = float(f1_score(y_modes[te], pred_mode, average="macro", zero_division=0))
        else:
            sc = StandardScaler()
            x_tr = sc.fit_transform(x_mat[tr])
            x_te = sc.transform(x_mat[te])
            is_linear = tier_name in ("B1", "B2")

            f1_c, auc_c = [], []
            for c_i in range(4):
                if len(np.unique(y_cats[te, c_i])) < 2:
                    continue
                clf = (
                    LogisticRegression(C=0.5, class_weight="balanced", max_iter=300, random_state=42)
                    if is_linear
                    else ExtraTreesClassifier(
                        n_estimators=200, max_depth=6, class_weight="balanced", random_state=42 + c_i, n_jobs=1
                    )
                )
                clf.fit(x_tr, y_cats[tr, c_i])
                p_te = clf.predict_proba(x_te)[:, 1]
                p_tr = clf.predict_proba(x_tr)[:, 1]
                bth = _tune_threshold(y_cats[tr, c_i], p_tr, np.linspace(0.25, 0.70, 19))
                f1_c.append(f1_score(y_cats[te, c_i], (p_te >= bth).astype(int), zero_division=0))
                auc_c.append(roc_auc_score(y_cats[te, c_i], p_te))
            cf1 = float(np.mean(f1_c)) if f1_c else 0.0
            cauc = float(np.mean(auc_c)) if auc_c else 0.5

            f1_m = []
            for m_i in range(14):
                if len(np.unique(y_modes[tr, m_i])) < 2 or len(np.unique(y_modes[te, m_i])) < 2:
                    continue
                clf = (
                    LogisticRegression(C=0.5, class_weight="balanced", max_iter=300, random_state=42)
                    if is_linear
                    else ExtraTreesClassifier(
                        n_estimators=200, max_depth=6, class_weight="balanced", random_state=100 + m_i, n_jobs=1
                    )
                )
                clf.fit(x_tr, y_modes[tr, m_i])
                p_te = clf.predict_proba(x_te)[:, 1]
                p_tr = clf.predict_proba(x_tr)[:, 1]
                bth = _tune_threshold(y_modes[tr, m_i], p_tr, np.linspace(0.20, 0.70, 21))
                f1_m.append(f1_score(y_modes[te, m_i], (p_te >= bth).astype(int), zero_division=0))
            mf1 = float(np.mean(f1_m)) if f1_m else 0.0

        cat_f1s.append(cf1)
        cat_aucs.append(cauc)
        mode_f1s.append(mf1)
        per_framework[str(held_fw)] = {"n": n_te, "cat_f1": cf1, "cat_auc": cauc, "mode14_f1": mf1}

    return {
        "lofog_cat_f1_mean": float(np.mean(cat_f1s)),
        "lofog_cat_f1_sd": float(np.std(cat_f1s)),
        "lofog_cat_f1_ci95": compute_metric_ci(cat_f1s),
        "lofog_cat_auc_mean": float(np.mean(cat_aucs)),
        "lofog_cat_auc_sd": float(np.std(cat_aucs)),
        "lofog_mode14_f1_mean": float(np.mean(mode_f1s)),
        "lofog_mode14_f1_sd": float(np.std(mode_f1s)),
        "lofog_per_framework": per_framework,
    }


def compute_lofog_error_breakdown(
    x_m3: np.ndarray,
    mas_names: np.ndarray,
    y_modes: np.ndarray,
    frameworks: Tuple[str, ...] = ("AG2", "MetaGPT"),
) -> Dict[str, Any]:
    """Compute per-mode confusion matrices for LOFOG target frameworks."""
    breakdown: Dict[str, Any] = {}
    for held_fw in frameworks:
        te = mas_names == held_fw
        tr = ~te
        sc = StandardScaler()
        x_tr, x_te = sc.fit_transform(x_m3[tr]), sc.transform(x_m3[te])
        fw_modes: Dict[str, Any] = {}
        for m_i, mname in enumerate(MODES_14):
            tr_pos = int(y_modes[tr, m_i].sum())
            te_pos = int(y_modes[te, m_i].sum())
            if len(np.unique(y_modes[tr, m_i])) < 2 or len(np.unique(y_modes[te, m_i])) < 2:
                fw_modes[mname] = {"tr_pos": tr_pos, "te_pos": te_pos, "skipped": True}
                continue
            clf = ExtraTreesClassifier(
                n_estimators=200, max_depth=6, class_weight="balanced", random_state=100 + m_i, n_jobs=1
            ).fit(x_tr, y_modes[tr, m_i])
            p_te, p_tr = clf.predict_proba(x_te)[:, 1], clf.predict_proba(x_tr)[:, 1]
            bth = _tune_threshold(y_modes[tr, m_i], p_tr, np.linspace(0.20, 0.70, 21))
            pred = (p_te >= bth).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_modes[te, m_i], pred, labels=[0, 1]).ravel()
            fw_modes[mname] = {
                "tr_pos": tr_pos,
                "te_pos": te_pos,
                "pred_pos": int(pred.sum()),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
                "prec": float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0,
                "rec": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
                "f1": float(f1_score(y_modes[te, m_i], pred, zero_division=0)),
                "skipped": False,
            }
        breakdown[held_fw] = fw_modes
    return breakdown


def evaluate_few_shot_calibration(
    x_m3: np.ndarray,
    mas_names: np.ndarray,
    y_cats: np.ndarray,
    y_modes: np.ndarray,
    k_budgets: Tuple[int, ...] = (10, 20),
    frameworks: Tuple[str, ...] = ("AG2", "MetaGPT", "ChatDev", "Magentic"),
    n_seeds: int = 5,
) -> Dict[str, Any]:
    """Evaluate threshold calibration and sample-weighted retraining with k target traces."""
    few_shot_cal: Dict[str, Any] = {f"k_{k}": {} for k in k_budgets}
    for held_fw in frameworks:
        idx_fw = np.where(mas_names == held_fw)[0]
        tr_src = np.where(mas_names != held_fw)[0]
        sc0 = StandardScaler()
        x_tr0 = sc0.fit_transform(x_m3[tr_src])
        x_fw0 = sc0.transform(x_m3[idx_fw])

        cat_src = {}
        for c_i in range(4):
            clf0 = ExtraTreesClassifier(
                n_estimators=200, max_depth=6, class_weight="balanced", random_state=42 + c_i, n_jobs=1
            ).fit(x_tr0, y_cats[tr_src, c_i])
            th0 = _tune_threshold(y_cats[tr_src, c_i], clf0.predict_proba(x_tr0)[:, 1], np.linspace(0.25, 0.70, 19))
            cat_src[c_i] = (clf0.predict_proba(x_fw0)[:, 1], th0)

        mode_src = {}
        for m_i in range(14):
            if len(np.unique(y_modes[tr_src, m_i])) < 2:
                continue
            clf0 = ExtraTreesClassifier(
                n_estimators=200, max_depth=6, class_weight="balanced", random_state=100 + m_i, n_jobs=1
            ).fit(x_tr0, y_modes[tr_src, m_i])
            th0 = _tune_threshold(y_modes[tr_src, m_i], clf0.predict_proba(x_tr0)[:, 1], np.linspace(0.20, 0.70, 21))
            mode_src[m_i] = (clf0.predict_proba(x_fw0)[:, 1], th0)

        for k_cal in k_budgets:
            c_z, c_tc, c_rt, m_z, m_tc, m_rt = [], [], [], [], [], []
            for seed in range(n_seeds):
                rng = np.random.RandomState(42 + seed)
                perm_l = rng.permutation(len(idx_fw))
                cal_l, ev_l = perm_l[:k_cal], perm_l[k_cal:]
                cal_i, ev_i = idx_fw[cal_l], idx_fw[ev_l]
                x_ev0, x_cal0 = x_fw0[ev_l], x_fw0[cal_l]

                cf0, cf1, cf2 = [], [], []
                for c_i in range(4):
                    if len(np.unique(y_cats[ev_i, c_i])) < 2:
                        continue
                    p_fw0, th0 = cat_src[c_i]
                    p_cal0, p_ev0 = p_fw0[cal_l], p_fw0[ev_l]
                    cf0.append(f1_score(y_cats[ev_i, c_i], (p_ev0 >= th0).astype(int), zero_division=0))
                    if len(np.unique(y_cats[cal_i, c_i])) == 2:
                        th1 = _tune_threshold(y_cats[cal_i, c_i], p_cal0, np.linspace(0.05, 0.85, 33))
                        cf1.append(f1_score(y_cats[ev_i, c_i], (p_ev0 >= th1).astype(int), zero_division=0))
                    else:
                        cf1.append(
                            f1_score(
                                y_cats[ev_i, c_i],
                                np.full(len(ev_i), int(y_cats[cal_i, c_i][0])),
                                zero_division=0,
                            )
                        )
                    x_aug = np.vstack([x_tr0, x_cal0])
                    y_aug = np.concatenate([y_cats[tr_src, c_i], y_cats[cal_i, c_i]])
                    sw = np.concatenate([np.ones(len(tr_src)), np.full(len(cal_i), max(1.0, len(tr_src) / (4.0 * k_cal)))])
                    clf2 = RandomForestClassifier(
                        n_estimators=200, max_depth=8, class_weight="balanced_subsample", random_state=42 + c_i, n_jobs=1
                    ).fit(x_aug, y_aug, sample_weight=sw)
                    p_ev2, p_cal2 = clf2.predict_proba(x_ev0)[:, 1], clf2.predict_proba(x_cal0)[:, 1]
                    th2 = (
                        _tune_threshold(y_cats[cal_i, c_i], p_cal2, np.linspace(0.15, 0.75, 25))
                        if len(np.unique(y_cats[cal_i, c_i])) == 2
                        else th0
                    )
                    cf2.append(f1_score(y_cats[ev_i, c_i], (p_ev2 >= th2).astype(int), zero_division=0))
                c_z.append(np.mean(cf0))
                c_tc.append(np.mean(cf1))
                c_rt.append(np.mean(cf2))

                mf0, mf1, mf2 = [], [], []
                for m_i in range(14):
                    if m_i not in mode_src or len(np.unique(y_modes[ev_i, m_i])) < 2:
                        continue
                    p_fw0, th0 = mode_src[m_i]
                    p_cal0, p_ev0 = p_fw0[cal_l], p_fw0[ev_l]
                    mf0.append(f1_score(y_modes[ev_i, m_i], (p_ev0 >= th0).astype(int), zero_division=0))
                    if len(np.unique(y_modes[cal_i, m_i])) == 2:
                        th1 = _tune_threshold(y_modes[cal_i, m_i], p_cal0, np.linspace(0.05, 0.85, 33))
                        mf1.append(f1_score(y_modes[ev_i, m_i], (p_ev0 >= th1).astype(int), zero_division=0))
                    else:
                        mf1.append(
                            0.0
                            if np.sum(y_modes[cal_i, m_i]) == 0
                            else f1_score(y_modes[ev_i, m_i], np.ones(len(ev_i), dtype=int), zero_division=0)
                        )
                    x_aug = np.vstack([x_tr0, x_cal0])
                    y_aug = np.concatenate([y_modes[tr_src, m_i], y_modes[cal_i, m_i]])
                    sw = np.concatenate([np.ones(len(tr_src)), np.full(len(cal_i), max(1.0, len(tr_src) / (4.0 * k_cal)))])
                    clf2 = RandomForestClassifier(
                        n_estimators=200, max_depth=8, class_weight="balanced_subsample", random_state=100 + m_i, n_jobs=1
                    ).fit(x_aug, y_aug, sample_weight=sw)
                    p_ev2, p_cal2 = clf2.predict_proba(x_ev0)[:, 1], clf2.predict_proba(x_cal0)[:, 1]
                    th2 = (
                        _tune_threshold(y_modes[cal_i, m_i], p_cal2, np.linspace(0.15, 0.75, 25))
                        if len(np.unique(y_modes[cal_i, m_i])) == 2
                        else th0
                    )
                    mf2.append(f1_score(y_modes[ev_i, m_i], (p_ev2 >= th2).astype(int), zero_division=0))
                m_z.append(np.mean(mf0))
                m_tc.append(np.mean(mf1))
                m_rt.append(np.mean(mf2))

            few_shot_cal[f"k_{k_cal}"][held_fw] = {
                "cat_zero": float(np.mean(c_z)),
                "cat_thcal": float(np.mean(c_tc)),
                "cat_retrain": float(np.mean(c_rt)),
                "mode_zero": float(np.mean(m_z)),
                "mode_thcal": float(np.mean(m_tc)),
                "mode_retrain": float(np.mean(m_rt)),
            }
    return few_shot_cal


def compute_n30_confidence_intervals(
    df: pd.DataFrame,
    x_m3: np.ndarray,
    y_cats: np.ndarray,
    frameworks: Tuple[str, ...] = ("AppWorld", "HyperAgent", "OpenManus"),
) -> Dict[str, Any]:
    """Compute Wilson failure-rate CIs and bootstrap LOFOG CIs for n=30 frameworks."""
    n30_ci: Dict[str, Any] = {}
    for fw in frameworks:
        sub = df[df["mas_name"] == fw]
        k_f, n_f = int(sub["any_failure"].sum()), len(sub)
        lo_w, hi_w = wilson_ci(k_f, n_f)
        te = (df["mas_name"] == fw).values
        tr = ~te
        sc = StandardScaler()
        x_tr, x_te = sc.fit_transform(x_m3[tr]), sc.transform(x_m3[te])
        preds_c, probs_c, trues_c = [], [], []
        for c_i in range(4):
            if len(np.unique(y_cats[te, c_i])) < 2:
                continue
            clf = ExtraTreesClassifier(
                n_estimators=200, max_depth=6, class_weight="balanced", random_state=42 + c_i, n_jobs=1
            ).fit(x_tr, y_cats[tr, c_i])
            p_te, p_tr = clf.predict_proba(x_te)[:, 1], clf.predict_proba(x_tr)[:, 1]
            bth = _tune_threshold(y_cats[tr, c_i], p_tr, np.linspace(0.25, 0.70, 19))
            preds_c.append((p_te >= bth).astype(int))
            probs_c.append(p_te)
            trues_c.append(y_cats[te, c_i])

        rng = np.random.RandomState(42)
        bf1, bauc = [], []
        for _ in range(1000):
            bi = rng.randint(0, n_f, size=n_f)
            fs = [
                f1_score(trues_c[j][bi], preds_c[j][bi], zero_division=0)
                for j in range(len(trues_c))
                if len(np.unique(trues_c[j][bi])) == 2
            ]
            au = [
                roc_auc_score(trues_c[j][bi], probs_c[j][bi])
                for j in range(len(trues_c))
                if len(np.unique(trues_c[j][bi])) == 2
            ]
            if fs:
                bf1.append(np.mean(fs))
            if au:
                bauc.append(np.mean(au))

        n30_ci[fw] = {
            "fail_rate": float(k_f / n_f),
            "wilson_ci95": [lo_w, hi_w],
            "wilson_width_pp": float((hi_w - lo_w) * 100.0),
            "lofog_cat_f1_ci95": [float(np.percentile(bf1, 2.5)), float(np.percentile(bf1, 97.5))],
            "lofog_cat_f1_width": float(np.percentile(bf1, 97.5) - np.percentile(bf1, 2.5)),
            "lofog_cat_auc_ci95": [float(np.percentile(bauc, 2.5)), float(np.percentile(bauc, 97.5))],
            "lofog_cat_auc_width": float(np.percentile(bauc, 97.5) - np.percentile(bauc, 2.5)),
        }
    return n30_ci


def evaluate_matched_subset(
    df: pd.DataFrame,
    raw_data: List[Dict[str, Any]],
    matched_size: int = 851,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run 5-fold CV across all 7 tiers on an exact matched deduplicated subset."""
    df_clean = df[df["is_unique_nonempty"] == 1].copy().reset_index(drop=True)
    df_sub, _ = train_test_split(
        df_clean,
        train_size=matched_size,
        stratify=df_clean["macro_class"].values,
        random_state=random_state,
    )
    df_sub = df_sub.reset_index(drop=True)
    raw_texts_sub = [raw_data[int(r["row_idx"])]["trace"]["trajectory"] for _, r in df_sub.iterrows()]
    tiers_sub = build_feature_tiers(
        df_sub, raw_texts_sub, random_state=random_state, include_matched_rf=True
    )
    y_cats_sub = df_sub[["success", "cat_1", "cat_2", "cat_3"]].values
    y_modes_sub = df_sub[[f"mode_{m}" for m in MODES_14]].values
    y_strat_sub = df_sub["macro_class"].values

    matched_res: Dict[str, Any] = {}
    for tname, x_mat in tiers_sub.items():
        res = evaluate_cv_tier(
            x_mat,
            y_cats_sub,
            y_modes_sub,
            y_strat_sub,
            tname,
            n_splits=5,
            random_state=random_state,
            raw_texts=raw_texts_sub,
        )
        res.pop("_oof_pred_cats", None)
        res.pop("_oof_pred_modes", None)
        matched_res[tname] = {
            "cat_f1_mean": res["cat_f1_mean"],
            "cat_f1_sd": res["cat_f1_sd"],
            "cat_f1_ci95": res["cat_f1_ci95"],
            "cat_auc_mean": res["cat_auc_mean"],
            "mode14_f1_mean": res["mode14_f1_mean"],
            "mode14_f1_sd": res["mode14_f1_sd"],
            "mode14_f1_ci95": res["mode14_f1_ci95"],
            "mode14_auc_mean": res["mode14_auc_mean"],
        }
    return matched_res


def evaluate_feature_importance(
    df: pd.DataFrame,
    y_cats: np.ndarray,
    y_strat: np.ndarray,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compute Random Forest Gini (MDI) and out-of-fold Permutation Importance."""
    x_12 = df[[f"{k}_AT" for k in METRIC_NAMES]].values
    imp_12 = np.zeros(12)
    for c_i in range(4):
        rf = RandomForestClassifier(
            n_estimators=300, max_depth=10, class_weight="balanced_subsample", random_state=42 + c_i, n_jobs=1
        ).fit(x_12, y_cats[:, c_i])
        imp_12 += rf.feature_importances_ / 4.0

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    perm_12 = np.zeros(12)
    for tr, te in skf.split(x_12, y_strat):
        for c_i in range(4):
            rf = RandomForestClassifier(
                n_estimators=200, max_depth=10, class_weight="balanced_subsample", random_state=42 + c_i, n_jobs=1
            ).fit(x_12[tr], y_cats[tr, c_i])
            pi = permutation_importance(rf, x_12[te], y_cats[te, c_i], n_repeats=5, random_state=42, n_jobs=1)
            perm_12 += pi.importances_mean / 20.0

    return (
        {k: float(imp_12[i]) for i, k in enumerate(METRIC_NAMES)},
        {k: float(perm_12[i]) for i, k in enumerate(METRIC_NAMES)},
    )


def evaluate_broadcast_ablation(
    df: pd.DataFrame,
    raw_data: List[Dict[str, Any]],
    x_m1: np.ndarray,
    y_cats: np.ndarray,
    y_modes: np.ndarray,
    y_strat: np.ndarray,
) -> Dict[str, Any]:
    """Ablate Eq. (1) broadcast normalization (1/|R_t|) against naive fan-out (1.0)."""
    norm_rows, naiv_rows = [], []
    for _, r in df.iterrows():
        item = raw_data[int(r["row_idx"])]
        _, e_at, decl = parse_trace_events(item["mas_name"], item["trace"].get("trajectory") or "")
        e_at_early = e_at[: max(1, len(e_at) // 3)] if e_at else []
        mn, mne = compute_12_metrics(e_at, decl, True), compute_12_metrics(e_at_early, decl, True)
        mv, mve = compute_12_metrics(e_at, decl, False), compute_12_metrics(e_at_early, decl, False)
        for k in METRIC_NAMES:
            mn[f"{k}_delta"] = mn[k] - mne[k]
            mv[f"{k}_delta"] = mv[k] - mve[k]
        norm_rows.append(mn)
        naiv_rows.append(mv)

    df_norm = pd.DataFrame(norm_rows)
    df_naiv = pd.DataFrame(naiv_rows)
    bmask = (df_norm["broadcast_events"] > 0).values
    x_m3_naiv = np.hstack([
        np.log1p(df[["L_A", "V_A", "L_AT", "V_AT", "char_len", "word_len"]].values),
        x_m1,
        df_naiv[METRIC_NAMES + [f"{k}_delta" for k in METRIC_NAMES]].values,
        df[["E_A_simple", "E_AT_simple"]].values,
    ])
    naiv_cv = evaluate_cv_tier(x_m3_naiv, y_cats, y_modes, y_strat, "M3_naive")

    return {
        "n_broadcast_traces": int(bmask.sum()),
        "D_simple_norm": float(df_norm["D"].mean()),
        "D_simple_naive": float(df_naiv["D"].mean()),
        "D_weighted_bcast_norm": float(df_norm.loc[bmask, "D_weighted"].mean()),
        "D_weighted_bcast_naive": float(df_naiv.loc[bmask, "D_weighted"].mean()),
        "A_turn_ag2_bcast_norm": float(df_norm.loc[bmask & (df["mas_name"].values == "AG2"), "A_turn"].mean()),
        "A_turn_ag2_bcast_naive": float(df_naiv.loc[bmask & (df["mas_name"].values == "AG2"), "A_turn"].mean()),
        "Q_mod_bcast_norm": float(df_norm.loc[bmask, "Q_mod"].mean()),
        "Q_mod_bcast_naive": float(df_naiv.loc[bmask, "Q_mod"].mean()),
        "M3_naive_cat_f1": float(naiv_cv["cat_f1_mean"]),
        "M3_naive_cat_sd": float(naiv_cv["cat_f1_sd"]),
        "M3_naive_cat_auc": float(naiv_cv["cat_auc_mean"]),
        "M3_naive_mode14_f1": float(naiv_cv["mode14_f1_mean"]),
        "M3_naive_mode14_sd": float(naiv_cv["mode14_f1_sd"]),
        "M3_naive_mode14_auc": float(naiv_cv["mode14_auc_mean"]),
    }


def evaluate_framework_feature_ablation(
    df: pd.DataFrame,
    tiers: Dict[str, np.ndarray],
    y_cats: np.ndarray,
    y_modes: np.ndarray,
    y_strat: np.ndarray,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Test whether topology improves 5-fold CV when framework identity is explicitly supplied."""
    from sklearn.preprocessing import OneHotEncoder

    fw_ohe = OneHotEncoder(sparse_output=False).fit_transform(df[["mas_name"]].values)
    x_b1_6 = np.log1p(df[["L_A", "V_A", "L_AT", "V_AT", "char_len", "word_len"]].values)
    configs = [
        ("FW_only_RF", fw_ohe, "FW_RF"),
        ("FW_only_LR", fw_ohe, "B1"),
        ("FW_plus_B1_RF", np.hstack([fw_ohe, tiers["B1"]]), "FW_B1_RF"),
        ("FW_plus_B1_LR", np.hstack([fw_ohe, tiers["B1"]]), "B1"),
        ("FW_plus_B1_6_RF", np.hstack([fw_ohe, x_b1_6]), "FW_B1_6_RF"),
        ("FW_plus_M2_RF", np.hstack([fw_ohe, tiers["M2"]]), "FW_M2_RF"),
        ("FW_plus_M3_RF", np.hstack([fw_ohe, tiers["M3"]]), "FW_M3_RF"),
    ]
    results: Dict[str, Any] = {}
    oof_preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for label, x_mat, tier_mode in configs:
        cv_res = evaluate_cv_tier(
            x_mat,
            y_cats,
            y_modes,
            y_strat,
            tier_mode,
            n_splits=5,
            random_state=random_state,
        )
        oof_c = cv_res.pop("_oof_pred_cats")
        oof_m = cv_res.pop("_oof_pred_modes")
        cv_res.pop("ms_per_trace", None)
        results[label] = cv_res
        oof_preds[label] = (oof_c, oof_m)

    results["paired_tests"] = {
        "FW_only_RF_to_FW_plus_M2_RF": {
            "cat": paired_bootstrap_test(y_cats, oof_preds["FW_only_RF"][0], oof_preds["FW_plus_M2_RF"][0], random_state=random_state),
            "mode14": paired_bootstrap_test(y_modes, oof_preds["FW_only_RF"][1], oof_preds["FW_plus_M2_RF"][1], random_state=random_state),
        },
        "FW_only_RF_to_FW_plus_M3_RF": {
            "cat": paired_bootstrap_test(y_cats, oof_preds["FW_only_RF"][0], oof_preds["FW_plus_M3_RF"][0], random_state=random_state),
            "mode14": paired_bootstrap_test(y_modes, oof_preds["FW_only_RF"][1], oof_preds["FW_plus_M3_RF"][1], random_state=random_state),
        },
        "FW_plus_B1_RF_to_FW_plus_M3_RF": {
            "cat": paired_bootstrap_test(y_cats, oof_preds["FW_plus_B1_RF"][0], oof_preds["FW_plus_M3_RF"][0], random_state=random_state),
            "mode14": paired_bootstrap_test(y_modes, oof_preds["FW_plus_B1_RF"][1], oof_preds["FW_plus_M3_RF"][1], random_state=random_state),
        },
        "FW_plus_B1_6_RF_to_FW_plus_M3_RF": {
            "cat": paired_bootstrap_test(y_cats, oof_preds["FW_plus_B1_6_RF"][0], oof_preds["FW_plus_M3_RF"][0], random_state=random_state),
            "mode14": paired_bootstrap_test(y_modes, oof_preds["FW_plus_B1_6_RF"][1], oof_preds["FW_plus_M3_RF"][1], random_state=random_state),
        },
    }
    return results
