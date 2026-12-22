"""Graph construction, broadcast normalization, and 12 topological metrics."""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Set

import networkx as nx
import numpy as np

if TYPE_CHECKING:
    import pandas as pd

from .constants import CAT1_MODES, CAT2_MODES, CAT3_MODES, METRIC_NAMES, MODES_14
from .parsers import Event, parse_trace_events


def compute_12_metrics(
    events: List[Event],
    declared_roles: Optional[Iterable[str]] = None,
    normalize_broadcast: bool = True,
) -> Dict[str, float]:
    """Compute the 12 size-normalized topological metrics on an event sequence.

    Parameters
    ----------
    events:
        Sequence of ``(sender, recipients, token_estimate)`` tuples.
    declared_roles:
        Optional set of configured roles to include even if silent/isolated.
    normalize_broadcast:
        When True (primary Eq. 1 rule), distribute unit turn weight ``1 / |R_t|``
        across recipients. When False, apply naive unweighted fan-out ``1.0``.
    """
    nodes: Set[str] = set(declared_roles) if declared_roles else set()
    for sender, recs, _ in events:
        nodes.add(sender)
        nodes.update(recs)
    if len(nodes) < 2:
        nodes = {"Agent_0", "Agent_1"}

    vertices = sorted(nodes)
    n = len(vertices)

    graph = nx.DiGraph()
    graph.add_nodes_from(vertices)

    out_w: Counter[str] = Counter()
    in_w: Counter[str] = Counter()
    pair_w: Counter[tuple[str, str]] = Counter()
    undir_pair_w: Counter[tuple[str, str]] = Counter()
    total_w = 0.0
    broadcast_events = 0

    for sender, recs, _ in events:
        k = max(1, len(recs))
        if k > 1:
            broadcast_events += 1
        w_step = (1.0 / k) if normalize_broadcast else 1.0
        for rec in recs:
            if sender == rec:
                continue
            out_w[sender] += w_step
            in_w[rec] += w_step
            pair_w[(sender, rec)] += w_step
            pair_key = (min(sender, rec), max(sender, rec))
            undir_pair_w[pair_key] += w_step
            total_w += w_step
            if graph.has_edge(sender, rec):
                graph[sender][rec]["weight"] += w_step
            else:
                graph.add_edge(sender, rec, weight=w_step)

    d_out = np.array([graph.out_degree(v) for v in vertices], dtype=float)
    d_in = np.array([graph.in_degree(v) for v in vertices], dtype=float)
    w_out = np.array([out_w[v] for v in vertices], dtype=float)
    w_in = np.array([in_w[v] for v in vertices], dtype=float)

    denom_free = float((n - 1) * (n - 2)) if n > 2 else 1.0
    if n > 2:
        c_out_bin = float(np.sum(np.max(d_out) - d_out)) / denom_free
        c_in_bin = float(np.sum(np.max(d_in) - d_in)) / denom_free
    else:
        c_out_bin = float(np.max(d_out) - np.min(d_out))
        c_in_bin = float(np.max(d_in) - np.min(d_in))

    w_out_share = (np.max(w_out) / total_w) if total_w > 0 else 0.0
    w_in_share = (np.max(w_in) / total_w) if total_w > 0 else 0.0
    c_out = float(np.clip(0.5 * c_out_bin + 0.5 * w_out_share, 0.0, 1.0))
    c_in = float(np.clip(0.5 * c_in_bin + 0.5 * w_in_share, 0.0, 1.0))

    touch_w = np.array([out_w[v] + in_w[v] for v in vertices], dtype=float)
    s_star = float(np.max(touch_w) / (2.0 * total_w)) if total_w > 0 else 0.0

    m_simple = graph.number_of_edges()
    density = float(m_simple) / float(n * (n - 1)) if n > 1 else 0.0
    weighted_density = float(total_w) / float(max(1, len(events)) * max(1, n - 1)) if n > 1 else 0.0

    recip_w = sum(
        min(w_uv, pair_w[(v, u)]) for (u, v), w_uv in pair_w.items() if (v, u) in pair_w
    )
    r_raw = (recip_w / total_w) if total_w > 0 else 0.0
    denom_rho = 1.0 - density if abs(1.0 - density) > 1e-3 else 1.0
    rho_adj = float(np.clip((r_raw - density) / denom_rho, -1.0, 1.0))

    if total_w > 0 and n > 1:
        p_out = np.sort(w_out / (np.sum(w_out) + 1e-9))
        idx_arr = np.arange(1, n + 1, dtype=float)
        a_turn = float(np.sum((2.0 * idx_arr - n - 1.0) * p_out) / (n - 1.0))
    else:
        a_turn = 0.0

    r_dyad = float(max(undir_pair_w.values()) / total_w) if (total_w > 0 and undir_pair_w) else 0.0

    undir = graph.to_undirected()
    if undir.number_of_edges() > 0 and n > 1:
        largest_cc = max(nx.connected_components(undir), key=len)
        if len(largest_cc) > 1:
            avg_sp = nx.average_shortest_path_length(undir.subgraph(largest_cc))
            d_short = float(avg_sp / max(1.0, len(largest_cc) - 1))
        else:
            d_short = 0.0
    else:
        d_short = 0.0

    if undir.number_of_edges() >= 2 and n >= 3:
        try:
            comms = nx.community.greedy_modularity_communities(undir, weight="weight")
            q_mod = float(np.clip(nx.community.modularity(undir, comms, weight="weight"), -0.5, 1.0))
        except Exception:
            q_mod = 0.0
    else:
        q_mod = 0.0

    if n >= 3 and graph.number_of_edges() > 0:
        btw = nx.betweenness_centrality(graph, normalized=True)
        c_btw = float(max(btw.values())) if btw else 0.0
    else:
        c_btw = 0.0

    active_thresh = (total_w / (3.0 * n)) if total_w > 0 else 0.0
    iso_cnt = sum(1 for v in vertices if (out_w[v] + in_w[v]) <= active_thresh)
    i_iso = float(iso_cnt) / float(n)

    num_events = len(events)
    late_events = events[(2 * num_events) // 3 :] if num_events >= 3 else events
    late_in: Counter[str] = Counter()
    late_out: Counter[str] = Counter()
    late_tot = 0.0
    for sender, recs, _ in late_events:
        k = max(1, len(recs))
        w_late = (1.0 / k) if normalize_broadcast else 1.0
        for rec in recs:
            if sender != rec:
                late_in[rec] += w_late
                late_out[sender] += w_late
                late_tot += w_late

    if late_tot > 0:
        sink_scores = [
            (late_in[v] / late_tot) * (late_in[v] / (late_in[v] + late_out[v] + 1e-6))
            for v in vertices
        ]
        v_sink_late = float(max(sink_scores))
    else:
        v_sink_late = 0.0

    return {
        "C_out": c_out,
        "C_in": c_in,
        "S_star": s_star,
        "rho_adj": rho_adj,
        "A_turn": a_turn,
        "R_dyad": r_dyad,
        "D": density,
        "D_weighted": weighted_density,
        "d_short": d_short,
        "Q_mod": q_mod,
        "C_btw": c_btw,
        "I_iso": i_iso,
        "V_sink_late": v_sink_late,
        "n_nodes": n,
        "n_edges_simple": m_simple,
        "n_events": num_events,
        "total_w": total_w,
        "broadcast_events": broadcast_events,
    }


def extract_corpus_features(
    raw_data: List[Dict[str, Any]],
    normalize_broadcast: bool = True,
) -> pd.DataFrame:
    """Extract the full feature matrix from raw MAST-Data JSON records."""
    import pandas as pd

    rows: List[Dict[str, Any]] = []
    seen_hashes: Set[str] = set()

    for idx, item in enumerate(raw_data):
        mas = item["mas_name"]
        llm = item["llm_name"]
        bm = item["benchmark_name"]
        traj = item["trace"].get("trajectory") or ""
        ann = item["mast_annotation"] or {}

        if any(ann.get(m) is None for m in MODES_14):
            continue

        stripped = traj.strip()
        traj_hash = (
            hashlib.md5(stripped.encode("utf-8", errors="ignore")).hexdigest()
            if stripped
            else f"empty_{idx}"
        )
        is_unique_nonempty = (len(stripped) > 50) and (traj_hash not in seen_hashes)
        if len(stripped) > 50:
            seen_hashes.add(traj_hash)

        e_a, e_at, decl_roles = parse_trace_events(mas, traj)
        m_a = compute_12_metrics(e_a, decl_roles, normalize_broadcast=normalize_broadcast)
        m_at = compute_12_metrics(e_at, decl_roles, normalize_broadcast=normalize_broadcast)
        e_at_early = e_at[: max(1, len(e_at) // 3)] if e_at else []
        m_at_early = compute_12_metrics(e_at_early, decl_roles, normalize_broadcast=normalize_broadcast)

        row: Dict[str, Any] = {
            "row_idx": idx,
            "mas_name": mas,
            "llm_name": llm,
            "benchmark_name": bm,
            "traj_hash": traj_hash,
            "is_unique_nonempty": int(is_unique_nonempty),
            "char_len": len(traj),
            "word_len": len(traj.split()),
            "L_A": m_a["n_events"],
            "V_A": m_a["n_nodes"],
            "E_A_simple": m_a["n_edges_simple"],
            "L_AT": m_at["n_events"],
            "V_AT": m_at["n_nodes"],
            "E_AT_simple": m_at["n_edges_simple"],
        }
        for k in METRIC_NAMES:
            row[f"{k}_A"] = m_a[k]
            row[f"{k}_AT"] = m_at[k]
            row[f"{k}_early"] = m_at_early[k]
            row[f"{k}_delta"] = m_at[k] - m_at_early[k]

        for m in MODES_14:
            row[f"mode_{m}"] = int(ann.get(m, 0))

        row["cat_1"] = int(any(row[f"mode_{m}"] == 1 for m in CAT1_MODES))
        row["cat_2"] = int(any(row[f"mode_{m}"] == 1 for m in CAT2_MODES))
        row["cat_3"] = int(any(row[f"mode_{m}"] == 1 for m in CAT3_MODES))
        row["any_failure"] = int(row["cat_1"] or row["cat_2"] or row["cat_3"])
        row["success"] = int(1 - row["any_failure"])
        row["total_modes"] = sum(row[f"mode_{m}"] for m in MODES_14)

        if row["success"] == 1:
            row["macro_class"] = 0
        else:
            c1_cnt = sum(row[f"mode_{m}"] for m in CAT1_MODES) / len(CAT1_MODES)
            c2_cnt = sum(row[f"mode_{m}"] for m in CAT2_MODES) / len(CAT2_MODES)
            c3_cnt = sum(row[f"mode_{m}"] for m in CAT3_MODES) / len(CAT3_MODES)
            row["macro_class"] = int(np.argmax([c1_cnt, c2_cnt, c3_cnt]) + 1)

        rows.append(row)

    return pd.DataFrame(rows)
