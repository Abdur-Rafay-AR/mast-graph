"""Section VI structural guardrail triggers and counterfactual graph-intervention evaluation."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .constants import METRIC_NAMES
from .metrics import compute_12_metrics
from .parsers import parse_trace_events


def _apply_counterfactual_edges(
    df: pd.DataFrame,
    raw_data: List[Dict[str, Any]],
    x_m3: np.ndarray,
    rf_any: RandomForestClassifier,
    rf_c2: RandomForestClassifier,
    mask: np.ndarray,
    kind: str,
) -> Dict[str, Any]:
    """Inject targeted peer-clarification or verifier-routing edges on flagged traces."""
    idxs = np.where(mask)[0]
    if len(idxs) == 0:
        return {"n": 0}
    x3_new, xat_new = [], []

    for idx_row in idxs:
        r = df.iloc[idx_row]
        item = raw_data[int(r["row_idx"])]
        e_a, e_at, decl = parse_trace_events(item["mas_name"], item["trace"].get("trajectory") or "")
        agents = sorted(
            set(u for u, _, _ in e_a if not u.startswith("Tool_"))
            | set(v for _, recs, _ in e_a for v in recs if not v.startswith("Tool_"))
        )
        if len(agents) < 2:
            agents = sorted(set(decl)) if len(decl) >= 2 else ["Agent_0", "Agent_1"]

        e_a_n, e_at_n = list(e_a), list(e_at)
        if kind in ("clarify_recip", "clarify_cross"):
            pc = Counter((u, v) for u, recs, _ in e_at for v in recs if u != v)
            for (u, v), count in pc.most_common(4):
                diff = count - pc[(v, u)]
                if diff > 0:
                    for _ in range(min(diff, 3)):
                        e_at_n.insert(len(e_at_n) // 2, (v, [u], 40))
                        if not u.startswith("Tool_") and not v.startswith("Tool_"):
                            e_a_n.append((v, [u], 40))
            if kind == "clarify_cross" and len(agents) >= 3:
                e_at_n.append((agents[1], [agents[2]], 35))
                e_at_n.append((agents[2], [agents[1]], 35))
                e_a_n.append((agents[1], [agents[2]], 35))
                e_a_n.append((agents[2], [agents[1]], 35))

        if kind in ("break_loop", "combined") and r["R_dyad_AT"] > 0.70 and len(agents) >= 3:
            pc = Counter(tuple(sorted((u, v))) for u, recs, _ in e_at for v in recs if u != v)
            if pc:
                ta, tb = pc.most_common(1)[0][0]
                others = [a for a in agents if a not in (ta, tb)]
                if others:
                    mid = len(e_at_n) // 2
                    e_at_n.insert(mid, (tb, [others[0]], 40))
                    e_at_n.insert(mid + 1, (others[0], [ta], 40))
                    e_a_n.append((tb, [others[0]], 40))
                    e_a_n.append((others[0], [ta], 40))

        if kind == "combined" and r["rho_adj_AT"] < -0.25:
            pc = Counter((u, v) for u, recs, _ in e_at for v in recs if u != v)
            for (u, v), count in pc.most_common(2):
                if pc[(v, u)] < count:
                    e_at_n.insert(len(e_at_n) // 2, (v, [u], 40))
                    if not u.startswith("Tool_") and not v.startswith("Tool_"):
                        e_a_n.append((v, [u], 40))

        if kind == "combined" and r["V_sink_late_AT"] < 0.15:
            ver_cands = [
                a
                for a in agents
                if any(tok in a.lower() for tok in ("test", "review", "verif", "exec", "critic", "supervisor"))
            ]
            verifier = ver_cands[0] if ver_cands else agents[-1]
            for sender in [a for a in agents if a != verifier][:2]:
                e_at_n.append((sender, [verifier], 45))
                e_a_n.append((sender, [verifier], 45))

        m_a_n = compute_12_metrics(e_a_n, decl)
        m_at_n = compute_12_metrics(e_at_n, decl)
        m_at_e = compute_12_metrics(e_at_n[: max(1, len(e_at_n) // 3)], decl)
        v1 = [m_a_n[k] for k in METRIC_NAMES]
        v2 = [m_at_n[k] for k in METRIC_NAMES] + [m_at_n[k] - m_at_e[k] for k in METRIC_NAMES]
        x3_new.append(
            np.concatenate([
                np.log1p([m_a_n["n_events"], m_a_n["n_nodes"], m_at_n["n_events"], m_at_n["n_nodes"], r["char_len"], r["word_len"]]),
                v1,
                v2,
                [m_a_n["n_edges_simple"], m_at_n["n_edges_simple"]],
            ])
        )
        xat_new.append([m_at_n[k] for k in METRIC_NAMES])

    x3_arr = np.asarray(x3_new)
    xat_arr = np.asarray(xat_new)

    def _pos_prob(clf: RandomForestClassifier, x_in: np.ndarray) -> np.ndarray:
        probs = clf.predict_proba(x_in)
        if probs.shape[1] == 1:
            cls_val = float(clf.classes_[0])
            return np.full(len(x_in), cls_val)
        return probs[:, 1]

    return {
        "n": int(len(idxs)),
        "rho_adj_before": float(df.iloc[idxs]["rho_adj_AT"].mean()),
        "rho_adj_after": float(xat_arr[:, 3].mean()),
        "A_turn_before": float(df.iloc[idxs]["A_turn_AT"].mean()),
        "A_turn_after": float(xat_arr[:, 4].mean()),
        "R_dyad_before": float(df.iloc[idxs]["R_dyad_AT"].mean()),
        "R_dyad_after": float(xat_arr[:, 5].mean()),
        "V_sink_before": float(df.iloc[idxs]["V_sink_late_AT"].mean()),
        "V_sink_after": float(xat_arr[:, 11].mean()),
        "p_any_before": float(_pos_prob(rf_any, x_m3[idxs]).mean()),
        "p_any_after": float(_pos_prob(rf_any, x3_arr).mean()),
        "p_cat2_before": float(_pos_prob(rf_c2, x_m3[idxs]).mean()),
        "p_cat2_after": float(_pos_prob(rf_c2, x3_arr).mean()),
    }


def evaluate_counterfactual_interventions(
    df: pd.DataFrame,
    raw_data: List[Dict[str, Any]],
    x_m3: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate Section VI structural guardrail triggers and offline counterfactual interventions."""
    rf_any = RandomForestClassifier(
        n_estimators=200, max_depth=10, class_weight="balanced_subsample", random_state=42, n_jobs=1
    ).fit(x_m3, df["any_failure"].values)
    rf_c2 = RandomForestClassifier(
        n_estimators=200, max_depth=10, class_weight="balanced_subsample", random_state=43, n_jobs=1
    ).fit(x_m3, df["cat_2"].values)

    flagged_mask = (
        (df["R_dyad_AT"] > 0.70) | (df["rho_adj_AT"] < -0.25) | (df["V_sink_late_AT"] < 0.15)
    ).values

    return {
        "n_flagged": int(flagged_mask.sum()),
        "flagged_fail_rate": float(df.loc[flagged_mask, "any_failure"].mean()),
        "unflagged_fail_rate": float(df.loc[~flagged_mask, "any_failure"].mean()),
        "rdyad_gt_070_n": int((df["R_dyad_AT"] > 0.70).sum()),
        "rdyad_gt_070_fail_rate": float(df.loc[df["R_dyad_AT"] > 0.70, "any_failure"].mean()),
        "rho_lt_neg025_n": int((df["rho_adj_AT"] < -0.25).sum()),
        "rho_lt_neg025_fail_rate": float(df.loc[df["rho_adj_AT"] < -0.25, "any_failure"].mean()),
        "vsink_lt_015_n": int((df["V_sink_late_AT"] < 0.15).sum()),
        "vsink_lt_015_fail_rate": float(df.loc[df["V_sink_late_AT"] < 0.15, "any_failure"].mean()),
        "clarify_recip_unidir": _apply_counterfactual_edges(
            df, raw_data, x_m3, rf_any, rf_c2, (df["rho_adj_AT"] < 0.0) & (df["any_failure"] == 1), "clarify_recip"
        ),
        "clarify_cross_unidir": _apply_counterfactual_edges(
            df, raw_data, x_m3, rf_any, rf_c2, (df["rho_adj_AT"] < 0.0) & (df["any_failure"] == 1), "clarify_cross"
        ),
        "break_loop_rdyad": _apply_counterfactual_edges(
            df, raw_data, x_m3, rf_any, rf_c2, (df["R_dyad_AT"] > 0.70) & (df["any_failure"] == 1), "break_loop"
        ),
        "combined_flagged": _apply_counterfactual_edges(
            df, raw_data, x_m3, rf_any, rf_c2, flagged_mask & (df["any_failure"] == 1), "combined"
        ),
    }
