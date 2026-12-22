#!/usr/bin/env python3
"""Tier 2 External Validation on Human-Annotated Benchmarks:
1. Who&When (Kevin355/Who_and_When: 126 Algorithm-Generated + 58 Hand-Crafted = 184 human-annotated traces)
   - Zero-shot MAST-trained M3 failure recall & category breakdown
   - Zero-shot structural node-centrality ranking for 'Who' (mistake_agent) vs random baseline
   - Prefix/rolling topological inflection correlation with 'When' (mistake_step)
2. MAD_human_labelled_dataset.json (19 human-annotated MAST traces, majority-vote consensus)
   - Agreement / correlation check between human consensus labels and MAST-Graph structural risk.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import networkx as nx
import numpy as np
import pyarrow.parquet as pq
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mast_graph.constants import METRIC_NAMES  # noqa: E402
from mast_graph.metrics import compute_12_metrics  # noqa: E402
from mast_graph.parsers import Event  # noqa: E402


def parse_who_and_when_history(history: List[Dict[str, Any]], split_name: str) -> Tuple[List[Event], List[Event], set[str], List[str]]:
    """Convert Who&When structured turn history into (events_A, events_AT, declared_roles, step_speakers)."""
    events_a: List[Event] = []
    events_at: List[Event] = []
    declared: set[str] = set()
    step_speakers: List[str] = []

    def norm_actor(turn: Dict[str, Any]) -> Tuple[str, str | None]:
        raw = str(turn.get("name") or turn.get("role") or "Agent").strip()
        m_arrow = re.match(r"^Orchestrator\s*\(->\s*([^)]+)\)$", raw)
        if m_arrow:
            return "Orchestrator", m_arrow.group(1).strip()
        if raw.startswith("Orchestrator"):
            return "Orchestrator", None
        if raw.lower() in ("human", "user"):
            return "Human", None
        if raw.lower() in ("computerterminal", "computer_terminal"):
            return "Tool_ComputerTerminal", None
        return raw, None

    prev_agent: str | None = None
    for idx, turn in enumerate(history):
        content = str(turn.get("content") or "")
        toks = max(10, len(content.split()))
        actor, explicit_target = norm_actor(turn)
        step_speakers.append(actor)
        if not actor.startswith("Tool_"):
            declared.add(actor)

        if explicit_target:
            tgt = "Tool_ComputerTerminal" if explicit_target.lower() in ("computerterminal", "computer_terminal") else explicit_target
            if not tgt.startswith("Tool_"):
                declared.add(tgt)
            events_at.append((actor, [tgt], toks))
            if not actor.startswith("Tool_") and not tgt.startswith("Tool_"):
                events_a.append((actor, [tgt], toks))
                prev_agent = actor
            continue

        if prev_agent and prev_agent != actor:
            events_at.append((prev_agent, [actor], toks))
            if not prev_agent.startswith("Tool_") and not actor.startswith("Tool_"):
                events_a.append((prev_agent, [actor], toks))
        if not actor.startswith("Tool_"):
            prev_agent = actor

    if not events_a and len(step_speakers) >= 2:
        for i in range(len(step_speakers) - 1):
            u, v = step_speakers[i], step_speakers[i + 1]
            if u != v:
                events_a.append((u, [v], 30))
                if not events_at:
                    events_at.append((u, [v], 30))

    return events_a, events_at, declared, step_speakers


def train_mast_m3_models() -> Tuple[Dict[str, RandomForestClassifier], Dict[str, float]]:
    """Train M3 classifiers on full MAST-Data (N=1,638) to evaluate zero-shot on Who&When."""
    with open(REPO_ROOT / "data" / "mast_graph_features.csv", "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    x_m1 = np.array([[float(r[f"{k}_A"]) for k in METRIC_NAMES] for r in rows])
    x_m2 = np.array([
        [float(r[f"{k}_AT"]) for k in METRIC_NAMES] + [float(r[f"{k}_delta"]) for k in METRIC_NAMES]
        for r in rows
    ])
    vol = np.log1p([[float(r[c]) for c in ("L_A", "V_A", "L_AT", "V_AT", "char_len", "word_len")] for r in rows])
    edges = np.array([[float(r["E_A_simple"]), float(r["E_AT_simple"])] for r in rows])
    x_m3 = np.hstack([vol, x_m1, x_m2, edges])

    models: Dict[str, RandomForestClassifier] = {}
    base_rates: Dict[str, float] = {}
    for tgt in ("any_failure", "cat_1", "cat_2", "cat_3"):
        y = np.array([int(r[tgt]) for r in rows])
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=10, class_weight="balanced_subsample", random_state=42, n_jobs=1
        )
        clf.fit(x_m3, y)
        models[tgt] = clf
        base_rates[tgt] = float(np.mean(y))
    return models, base_rates


def build_m3_vector(e_a: List[Event], e_at: List[Event], decl: set[str], raw_text: str) -> np.ndarray:
    ma = compute_12_metrics(e_a, decl, normalize_broadcast=True)
    mat = compute_12_metrics(e_at, decl, normalize_broadcast=True)
    mate = compute_12_metrics(e_at[: max(1, len(e_at) // 3)] if e_at else [], decl, normalize_broadcast=True)
    v1 = [ma[k] for k in METRIC_NAMES]
    v2 = [mat[k] for k in METRIC_NAMES] + [mat[k] - mate[k] for k in METRIC_NAMES]
    vol = np.log1p([ma["n_events"], ma["n_nodes"], mat["n_events"], mat["n_nodes"], len(raw_text), len(raw_text.split())])
    return np.concatenate([vol, v1, v2, [ma["n_edges_simple"], mat["n_edges_simple"]]])


def score_who_agents_from_graph(
    events_at: List[Event],
    candidates: List[str],
) -> Dict[str, Dict[str, float]]:
    """Purely structural per-agent scoring (no text) for Who&When culprit attribution."""
    g = nx.DiGraph()
    for c in candidates:
        g.add_node(c)
    out_w: Counter[str] = Counter()
    in_w: Counter[str] = Counter()
    pair_w: Counter[Tuple[str, str]] = Counter()
    total_w = 0.0

    for u, recs, _ in events_at:
        w = 1.0 / max(1, len(recs))
        for v in recs:
            if u == v:
                continue
            out_w[u] += w
            in_w[v] += w
            pair_w[(min(u, v), max(u, v))] += w
            total_w += w
            if g.has_edge(u, v):
                g[u][v]["weight"] += w
            else:
                g.add_edge(u, v, weight=w)

    btw = nx.betweenness_centrality(g, normalized=True) if g.number_of_nodes() >= 3 and g.number_of_edges() > 0 else {}
    # Unreciprocated out-imbalance + total activity share + betweenness + loop participation
    scores: Dict[str, Dict[str, float]] = {}
    for c in candidates:
        touch = (out_w[c] + in_w[c]) / max(1e-6, 2.0 * total_w)
        out_share = out_w[c] / max(1e-6, total_w)
        # Dyadic max share involving c
        c_dyad = max([w for (a, b), w in pair_w.items() if a == c or b == c] + [0.0]) / max(1e-6, total_w)
        c_btw = float(btw.get(c, 0.0))
        # Structural Risk Index: high activity/bottleneck/dyad involvement
        composite = 0.45 * touch + 0.30 * c_btw + 0.25 * c_dyad
        scores[c] = {
            "touch": float(touch),
            "out_share": float(out_share),
            "betweenness": c_btw,
            "dyad_share": float(c_dyad),
            "composite": float(composite),
        }
    return scores


def evaluate_who_and_when(models: Dict[str, RandomForestClassifier]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    all_x, all_meta = [], []

    for split_name, fname in [("Algorithm-Generated", "Algorithm-Generated.parquet"), ("Hand-Crafted", "Hand-Crafted.parquet")]:
        t = pq.read_table(REPO_ROOT / "data" / "external" / "who_and_when" / fname)
        rows = t.to_pylist()
        x_list = []
        top1_hits, top2_hits, mrrs, rand_top1, rand_mrr = [], [], [], [], []
        step_err_ratios = []
        n_candidates_list = []
        split_metrics_list = []

        for r in rows:
            hist = r["history"]
            raw_text = "\n".join(str(turn.get("content") or "") for turn in hist)
            e_a, e_at, decl, step_speakers = parse_who_and_when_history(hist, split_name)
            vec = build_m3_vector(e_a, e_at, decl, raw_text)
            x_list.append(vec)
            all_x.append(vec)
            mat = compute_12_metrics(e_at, decl, normalize_broadcast=True)
            split_metrics_list.append(mat)

            # Candidate agents (non-Human, matching mistake_agent namespace)
            true_agent = str(r.get("mistake_agent") or "").strip()
            # Normalize ComputerTerminal alias if needed
            cand_raw = sorted(set(
                str(turn.get("name") or turn.get("role") or "").strip()
                for turn in hist
                if (turn.get("name") or turn.get("role"))
            ))
            # Filter out Orchestrator parenthetical sub-labels in Hand-Crafted to match true_agent set
            cands = []
            for c in cand_raw:
                if c.lower() in ("human", "user") or c.startswith("Orchestrator ("):
                    continue
                if c == "Computer_terminal":
                    c_norm = "Tool_ComputerTerminal"
                elif c == "ComputerTerminal":
                    c_norm = "Tool_ComputerTerminal"
                else:
                    c_norm = c
                if c_norm not in cands:
                    cands.append(c_norm)
            if "Orchestrator" in step_speakers and "Orchestrator" not in cands:
                cands.append("Orchestrator")

            true_norm = (
                "Tool_ComputerTerminal"
                if true_agent in ("Computer_terminal", "ComputerTerminal")
                else ("Orchestrator" if true_agent.startswith("Orchestrator") else true_agent)
            )
            if true_norm in cands and len(cands) >= 2:
                sc_map = score_who_agents_from_graph(e_at, cands)
                ranked = sorted(cands, key=lambda c: sc_map[c]["composite"], reverse=True)
                rank_pos = ranked.index(true_norm) + 1
                top1_hits.append(1.0 if rank_pos == 1 else 0.0)
                top2_hits.append(1.0 if rank_pos <= 2 else 0.0)
                mrrs.append(1.0 / rank_pos)
                k_c = len(cands)
                n_candidates_list.append(k_c)
                rand_top1.append(1.0 / k_c)
                rand_mrr.append(sum(1.0 / i for i in range(1, k_c + 1)) / k_c)

            # Rolling structural inflection step vs true mistake_step
            try:
                m_step = int(r.get("mistake_step"))
            except Exception:
                m_step = -1
            if m_step >= 0 and len(e_at) >= 4:
                # Track step-by-step R_dyad + A_turn + |rho_adj| inflection
                prev_v = None
                max_jump, jump_idx = -1.0, 0
                for k in range(2, len(e_at) + 1):
                    mk = compute_12_metrics(e_at[:k], decl, normalize_broadcast=True)
                    cur_v = np.array([mk["R_dyad"], mk["A_turn"], mk["C_out"], mk["V_sink_late"]])
                    if prev_v is not None:
                        jump = float(np.linalg.norm(cur_v - prev_v))
                        if jump > max_jump:
                            max_jump = jump
                            jump_idx = k - 1
                    prev_v = cur_v
                pred_frac = jump_idx / max(1, len(e_at) - 1)
                true_frac = min(1.0, max(0.0, m_step / max(1, len(hist) - 1)))
                step_err_ratios.append(abs(pred_frac - true_frac))

        x_arr = np.asarray(x_list, dtype=float)
        preds_prob = {tgt: clf.predict_proba(x_arr)[:, 1] for tgt, clf in models.items()}

        out[split_name] = {
            "n_traces": len(rows),
            "zero_shot_m3_mean_p_any": float(np.mean(preds_prob["any_failure"])),
            "zero_shot_m3_recall_at_0.5": float(np.mean(preds_prob["any_failure"] >= 0.5)),
            "zero_shot_m3_recall_at_0.35": float(np.mean(preds_prob["any_failure"] >= 0.35)),
            "zero_shot_cat_rates_at_0.5": {
                c: float(np.mean(preds_prob[c] >= 0.5)) for c in ("cat_1", "cat_2", "cat_3")
            },
            "who_culprit_eval_n": len(top1_hits),
            "mean_candidate_agents": float(np.mean(n_candidates_list)) if n_candidates_list else 0.0,
            "who_top1_acc": float(np.mean(top1_hits)) if top1_hits else 0.0,
            "who_top1_random_baseline": float(np.mean(rand_top1)) if rand_top1 else 0.0,
            "who_top2_acc": float(np.mean(top2_hits)) if top2_hits else 0.0,
            "who_mrr": float(np.mean(mrrs)) if mrrs else 0.0,
            "who_mrr_random_baseline": float(np.mean(rand_mrr)) if rand_mrr else 0.0,
            "when_mean_abs_frac_error": float(np.mean(step_err_ratios)) if step_err_ratios else 0.0,
            "mean_topological_metrics": {
                m: float(np.mean([d[m] for d in split_metrics_list]))
                for m in ("D", "A_turn", "rho_adj", "R_dyad", "Q_mod", "C_btw", "V_sink_late")
            },
        }
        print(f"  Who&When [{split_name}] (n={len(rows)}): M3 recall@0.5={out[split_name]['zero_shot_m3_recall_at_0.5']:.3f}, "
              f"Who Top-1={out[split_name]['who_top1_acc']:.3f} vs Rand={out[split_name]['who_top1_random_baseline']:.3f}, "
              f"MRR={out[split_name]['who_mrr']:.3f} vs Rand={out[split_name]['who_mrr_random_baseline']:.3f}")

    # Combined summary across all 184 traces
    x_all = np.asarray(all_x, dtype=float)
    p_all = models["any_failure"].predict_proba(x_all)[:, 1]
    n_tot = out["Algorithm-Generated"]["who_culprit_eval_n"] + out["Hand-Crafted"]["who_culprit_eval_n"]
    w1, w2 = out["Algorithm-Generated"]["who_culprit_eval_n"], out["Hand-Crafted"]["who_culprit_eval_n"]
    out["Combined"] = {
        "n_traces": len(x_all),
        "zero_shot_m3_mean_p_any": float(np.mean(p_all)),
        "zero_shot_m3_recall_at_0.5": float(np.mean(p_all >= 0.5)),
        "who_culprit_eval_n": n_tot,
        "who_top1_acc": (w1 * out["Algorithm-Generated"]["who_top1_acc"] + w2 * out["Hand-Crafted"]["who_top1_acc"]) / max(1, n_tot),
        "who_top1_random_baseline": (w1 * out["Algorithm-Generated"]["who_top1_random_baseline"] + w2 * out["Hand-Crafted"]["who_top1_random_baseline"]) / max(1, n_tot),
        "who_mrr": (w1 * out["Algorithm-Generated"]["who_mrr"] + w2 * out["Hand-Crafted"]["who_mrr"]) / max(1, n_tot),
        "who_mrr_random_baseline": (w1 * out["Algorithm-Generated"]["who_mrr_random_baseline"] + w2 * out["Hand-Crafted"]["who_mrr_random_baseline"]) / max(1, n_tot),
    }
    return out


def evaluate_mad_human_labelled(models: Dict[str, RandomForestClassifier]) -> Dict[str, Any]:
    from mast_graph.parsers import parse_trace_events

    with open(REPO_ROOT / "data" / "MAD_human_labelled_dataset.json", "r", encoding="utf-8") as f:
        hl = json.load(f)

    x_list, y_any_human, y_burden_human = [], [], []
    for item in hl:
        raw_tr = item["trace"]
        traj = raw_tr.get("trajectory", "") if isinstance(raw_tr, dict) else str(raw_tr or "")
        mas = item["mas_name"]
        e_a, e_at, decl = parse_trace_events(mas, traj)
        x_list.append(build_m3_vector(e_a, e_at, decl, traj))
        # Majority vote (>=2 of 3 human annotators) per failure mode in that round
        consensus_modes = sum(
            1 for a in item["annotations"]
            if (int(bool(a.get("annotator_1"))) + int(bool(a.get("annotator_2"))) + int(bool(a.get("annotator_3")))) >= 2
        )
        y_any_human.append(1 if consensus_modes > 0 else 0)
        y_burden_human.append(consensus_modes)

    x_arr = np.asarray(x_list, dtype=float)
    p_any = models["any_failure"].predict_proba(x_arr)[:, 1]
    y_bin = np.asarray(y_any_human)
    auc = float(roc_auc_score(y_bin, p_any)) if len(np.unique(y_bin)) > 1 else None
    rho, p_rho = stats.spearmanr(p_any, y_burden_human)
    print(f"  MAD_human_labelled (n={len(hl)}): fail={int(np.sum(y_bin))}/{len(hl)}, M3 mean p_any={np.mean(p_any):.3f}, Spearman(p_any, consensus_modes)={rho:.3f}")
    return {
        "n_traces": len(hl),
        "human_consensus_failing_n": int(np.sum(y_bin)),
        "mean_p_any": float(np.mean(p_any)),
        "recall_at_0.5_on_failing": float(np.mean(p_any[y_bin == 1] >= 0.5)) if np.any(y_bin == 1) else 0.0,
        "auroc_if_both_classes": auc,
        "spearman_p_any_vs_mode_burden": float(rho) if not math.isnan(rho) else 0.0,
    }


def main() -> int:
    print("[Tier 2] Training M3 on MAST-Data (N=1,638) for zero-shot external validation...")
    models, base_rates = train_mast_m3_models()
    who_res = evaluate_who_and_when(models)
    hl_res = evaluate_mad_human_labelled(models)

    out = {
        "who_and_when_external": who_res,
        "mad_human_labelled_19": hl_res,
    }
    out_path = REPO_ROOT / "data" / "mast_graph_tier2_external_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved Tier 2 external validation results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
