#!/usr/bin/env python3
"""Generate publication-grade 300-DPI Figures 2, 7, and 8.

Outputs in figures/:
- Figure2_Topologies.png (empirical G_AT topologies)
- Figure7_Anytime_Cascades.png
- Figure8_Triage_And_External.png
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
FIG_DIR = REPO_ROOT / "figures"


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def polish_figure2(emp: Dict[str, Any]) -> None:
    """Render Figure2_Topologies.png as 4 publication-grade empirical G_AT networks."""
    from collections import Counter
    from matplotlib.lines import Line2D
    from mast_graph.parsers import parse_trace_events

    with open(REPO_ROOT / "data" / "MAD_full_dataset.json", "r", encoding="utf-8") as f:
        raw = json.load(f)

    def get_weights(row_idx: int):
        item = raw[row_idx]
        _, eat, decl = parse_trace_events(item["mas_name"], item["trace"].get("trajectory") or "")
        w: Counter[tuple[str, str]] = Counter()
        nodes = set(decl)
        for u, rs, _ in eat:
            nodes.add(u)
            for v in rs:
                nodes.add(v)
                if u != v:
                    w[(u, v)] += 1.0 / max(1, len(rs))
        return sorted(nodes), w

    def draw_edge(ax, p1, p2, weight, color="#475569", rad=0.14, show_label=True, ls="-", alpha=0.85, lpos=0.5):
        lw = 0.8 + 0.65 * np.log1p(weight)
        ax.annotate(
            "", xy=p2, xytext=p1,
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.40,head_width=0.22",
                lw=lw, color=color, ls=ls, alpha=alpha,
                connectionstyle=f"arc3,rad={rad}", shrinkA=9, shrinkB=9,
            ),
            zorder=2,
        )
        if show_label:
            mx = (1 - lpos) * p1[0] + lpos * p2[0] + rad * 0.55 * (p2[1] - p1[1])
            my = (1 - lpos) * p1[1] + lpos * p2[1] - rad * 0.55 * (p2[0] - p1[0])
            lbl = f"{int(round(weight))}" if weight >= 1.0 else f"{weight:.1f}"
            ax.text(
                mx, my, lbl, ha="center", va="center", fontsize=6.7, fontweight="bold",
                color=color, zorder=6,
                bbox=dict(boxstyle="square,pad=0.04", facecolor="white", edgecolor="none", alpha=0.85),
            )

    # 2x2 standard matplotlib rectangular axes (matches Figure 4 / Figure 5 / Figure 6)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 6.6), dpi=300)
    axes_flat = axes.flatten()

    # Format: (row_idx, title, xlabel_metrics, {node: (x, y, label, dx, dy, ha, va)})
    specs = [
        (
            1248,
            "(a) H1: Sub-Team Clique Siloing (ChatDev #6, Cat 1, $N_{ev}=112$)",
            "$Q_{mod} = 0.589$   |   $D = 0.222$   |   Cross-silo bridges = 1–2 turns",
            {
                "Counselor": (-0.95, 0.52, "Counselor", 0.0, 0.12, "center", "bottom"),
                "Chief Executive Officer": (-0.50, 0.52, "CEO", 0.0, 0.12, "center", "bottom"),
                "Chief Product Officer": (-0.95, -0.25, "CPO", 0.0, -0.13, "center", "top"),
                "Chief Technology Officer": (-0.42, -0.25, "CTO", 0.0, -0.13, "center", "top"),
                "Programmer": (0.25, 0.12, "Programmer", -0.05, 0.13, "right", "bottom"),
                "Code Reviewer": (0.25, 0.68, "Reviewer", 0.0, 0.12, "center", "bottom"),
                "Tool_CodeCompiler": (0.85, 0.52, "Tool:Compiler", 0.0, 0.12, "center", "bottom"),
                "Software Test Engineer": (0.32, -0.52, "Tester", 0.0, -0.13, "center", "top"),
                "Tool_TestExecutor": (0.90, -0.52, "Tool:Executor", 0.0, -0.13, "center", "top"),
            },
        ),
        (
            64,
            "(b) H2: Unidirectional Delegation (OpenManus #4, Cat 2, $N_{ev}=58$)",
            "$\\rho_{adj} = -0.345$   |   $A_{turn} = 0.862$   |   Reverse clarification = 0",
            {
                "User": (-0.88, 0.10, "User", 0.0, 0.14, "center", "bottom"),
                "PlanningFlow": (-0.30, 0.10, "PlanningFlow", 0.0, 0.14, "center", "bottom"),
                "Manus": (0.32, 0.10, "Manus", 0.0, 0.14, "center", "bottom"),
                "Tool_browser_use": (0.88, 0.10, "Tool:Browser", 0.0, 0.14, "center", "bottom"),
            },
        ),
        (
            933,
            "(c) H3: Late-Stage Sink Depletion (Magentic-One #156, Cat 3, $N_{ev}=15$)",
            "$V_{sink}^{late} = 0.125$   |   $I_{iso} = 0.250$   |   Two silent roles",
            {
                "user": (-0.88, 0.48, "User", 0.0, 0.12, "center", "bottom"),
                "MagenticOneOrchestrator": (-0.12, 0.05, "Orchestrator", 0.0, -0.15, "center", "top"),
                "Assistant": (-0.85, -0.52, "Assistant", 0.0, -0.13, "center", "top"),
                "WebSurfer": (0.55, 0.52, "WebSurfer", 0.0, 0.12, "center", "bottom"),
                "Tool_WebBrowser": (0.92, -0.05, "Tool:Browser", 0.0, 0.13, "center", "bottom"),
                "Tool_CodeTerminal": (0.45, -0.55, "Tool:Terminal", 0.0, -0.13, "center", "top"),
                "FileSurfer": (-0.28, -0.58, "FileSurfer (silent)", 0.0, -0.12, "center", "top"),
                "Coder": (-0.28, 0.58, "Coder (silent)", 0.0, 0.12, "center", "bottom"),
            },
        ),
        (
            1570,
            "(d) H4: Dyadic Loop Lock-In (MetaGPT #28, Mode 1.3, $N_{ev}=398$)",
            "$R_{dyad} = 0.975$ (388/398 turns)   |   $I_{iso} = 0.714$   |   $A_{turn} = 0.815$",
            {
                "Human": (-0.90, 0.45, "Human", 0.0, 0.12, "center", "bottom"),
                "SimpleCoder": (-0.90, -0.45, "Coder", 0.0, -0.13, "center", "top"),
                "Tool_CodeSynthesizer": (-0.30, -0.55, "Tool:Synth", 0.0, -0.13, "center", "top"),
                "SimpleTester": (-0.30, 0.05, "Tester", 0.0, -0.14, "center", "top"),
                "Tool_PytestRunner": (-0.30, 0.58, "Tool:Pytest", 0.0, 0.12, "center", "bottom"),
                "SimpleReviewer": (0.35, 0.05, "Reviewer", 0.0, 0.14, "center", "bottom"),
                "Tool_CodeAnalyzer": (0.92, 0.05, "Tool:Analyzer", 0.0, 0.14, "center", "bottom"),
            },
        ),
    ]

    for p_idx, (row_idx, title, metrics_lbl, node_spec) in enumerate(specs):
        ax = axes_flat[p_idx]
        ax.set_facecolor("white")
        ax.set_xlim(-1.18, 1.18)
        ax.set_ylim(-0.88, 0.88)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#334155")
            sp.set_linewidth(0.9)
        ax.set_title(title, fontsize=9.6, fontweight="bold", color="#0f172a", pad=7)
        ax.set_xlabel(metrics_lbl, fontsize=8.3, color="#334155", labelpad=5)

        _, w_map = get_weights(row_idx)
        for (u, v), wt in w_map.items():
            if u not in node_spec or v not in node_spec:
                continue
            p1 = (node_spec[u][0], node_spec[u][1])
            p2 = (node_spec[v][0], node_spec[v][1])
            rad = 0.18 if (v, u) in w_map else 0.04
            if p_idx == 3 and u == "Human" and v == "SimpleReviewer":
                rad = -0.22

            if p_idx == 0 and (u in ("Chief Technology Officer", "Programmer") and v in ("Programmer", "Software Test Engineer")) and wt <= 2:
                col, ls = "#b91c1c", "--"
            elif p_idx == 1 and u == "PlanningFlow" and v == "Manus":
                col, ls = "#b91c1c", "-"
            elif p_idx == 3 and set((u, v)) == {"SimpleReviewer", "Tool_CodeAnalyzer"}:
                col, ls = "#b91c1c", "-"
            else:
                col, ls = "#475569", "-"
            draw_edge(ax, p1, p2, wt, color=col, rad=rad, show_label=(wt >= 1.0), ls=ls)

        if p_idx == 1:
            p_m = (node_spec["Manus"][0], node_spec["Manus"][1])
            p_pf = (node_spec["PlanningFlow"][0], node_spec["PlanningFlow"][1])
            draw_edge(ax, p_m, p_pf, 0.1, color="#b91c1c", rad=0.28, show_label=False, ls=":", alpha=0.85)
            ax.text(0.01, -0.25, "missing reverse clarification ($w=0$)", ha="center", va="center",
                    fontsize=7.3, style="italic", color="#991b1b")

        for n_name, (nx_p, ny_p, lbl, dx, dy, ha, va) in node_spec.items():
            is_tool = n_name.startswith("Tool_")
            is_silent = (p_idx == 2 and n_name in ("FileSurfer", "Coder")) or (
                p_idx == 3 and n_name not in ("SimpleReviewer", "Tool_CodeAnalyzer")
            )
            is_hl = (p_idx == 1 and n_name in ("PlanningFlow", "Manus")) or (
                p_idx == 3 and n_name in ("SimpleReviewer", "Tool_CodeAnalyzer")
            )

            if is_silent:
                fc, ec, tc = "#e2e8f0", "#64748b", "#475569"
            elif is_tool:
                fc, ec, tc = "#f59e0b", "#0f172a", "#0f172a"
            elif is_hl:
                fc, ec, tc = "#dc2626", "#0f172a", "#7f1d1d"
            else:
                fc, ec, tc = "#2563eb", "#0f172a", "#0f172a"

            marker = "s" if is_tool else "o"
            ax.scatter([nx_p], [ny_p], s=145 if not is_silent else 110, marker=marker,
                       facecolor=fc, edgecolor=ec, linewidth=1.1, zorder=4)
            ax.text(nx_p + dx, ny_p + dy, lbl, ha=ha, va=va, fontsize=7.6,
                    fontweight="semibold" if not is_silent else "normal", color=tc, zorder=5)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="LLM Agent", markerfacecolor="#2563eb", markeredgecolor="#0f172a", markersize=7.5),
        Line2D([0], [0], marker="s", color="w", label="Tool / Environment", markerfacecolor="#f59e0b", markeredgecolor="#0f172a", markersize=7.0),
        Line2D([0], [0], marker="o", color="w", label="Pathology-Involved Actor", markerfacecolor="#dc2626", markeredgecolor="#0f172a", markersize=7.5),
        Line2D([0], [0], marker="o", color="w", label="Silent / Marginalized", markerfacecolor="#e2e8f0", markeredgecolor="#64748b", markersize=7.0),
        Line2D([0], [0], color="#475569", lw=1.6, label="Normal Flow ($w_{uv}$)"),
        Line2D([0], [0], color="#b91c1c", lw=2.0, ls="-", label="Bottleneck / Lock-In / Missing Edge"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=6, fontsize=8.0, frameon=True,
               edgecolor="#cbd5e1", facecolor="white", bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout(rect=[0, 0.045, 1, 1], pad=1.0)
    plt.savefig(FIG_DIR / "Figure2_Topologies.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figure7(nov: Dict[str, Any], emp: Dict[str, Any]) -> None:
    """Figure 7: (a) Anytime Prefix Forecasting vs Post-Hoc Boundary; (b) Cascade Amplification."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.4), dpi=300)

    n_eval = int(nov.get("n_unique_eval", emp["metadata"]["n_unique_nonempty"]))
    # Panel (a): Anytime prefix forecasting
    pref = nov["experiment_1_early_prefix"]["anytime_prefix_cv"]
    keys = ["25pct", "33pct", "50pct", "75pct", "100pct"]
    pcts = [25, 33, 50, 75, 100]
    m3_f1 = [pref[k]["m3_cat_f1"] for k in keys]
    m3_sd = [pref[k]["m3_cat_f1_sd"] for k in keys]
    m3_auc = [pref[k]["m3_cat_auc"] for k in keys]
    m3_mode = [pref[k]["m3_mode14_f1"] for k in keys]
    b1_f1 = [pref[k]["b1_cat_f1"] for k in keys]
    pct_full_50 = 100.0 * m3_f1[2] / max(1e-9, m3_f1[4])

    ax1.errorbar(pcts, m3_f1, yerr=m3_sd, marker="o", lw=2.3, capsize=4, color="#1d4ed8", label="M3 Combined (Vol+Topo+Tok): Cat F1")
    ax1.plot(pcts, m3_auc, marker="s", lw=2.2, ls="-.", color="#0284c7", label="M3 Combined (Vol+Topo+Tok): Cat AUROC")
    ax1.plot(pcts, m3_mode, marker="^", lw=1.9, ls=":", color="#7c3aed", label="M3 Combined (Vol+Topo+Tok): 14-Mode F1")
    ax1.plot(pcts, b1_f1, marker="D", lw=2.0, ls="--", color="#64748b", label="B1-4 Prefix Vol (Matched RF): Cat F1")

    ax1.axvline(100, color="#dc2626", lw=1.8, ls="--", alpha=0.85)
    ax1.axvspan(95.5, 103.5, color="#fee2e2", alpha=0.45)
    ax1.text(94.0, 0.605, "Post-Hoc LLM Judges\n(EDGE / MAScope)\nRequire 100% Trace", ha="right", va="center",
             fontsize=8.0, fontweight="bold", color="#991b1b",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff1f2", edgecolor="#dc2626", lw=1.0))

    ax1.annotate(
        f"25% turns: {m3_f1[0]:.3f} F1\n(+{m3_f1[0]-b1_f1[0]:.3f} vs. B1)",
        xy=(25, m3_f1[0]), xytext=(27, 0.675),
        arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.2),
        fontsize=7.9, fontweight="bold", color="#1e3a8a",
    )
    ax1.annotate(
        f"50% turns: {m3_f1[2]:.3f} F1\n({pct_full_50:.1f}% of full-trace)",
        xy=(50, m3_f1[2]), xytext=(52, 0.905),
        arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.2),
        fontsize=7.9, fontweight="bold", color="#1e3a8a",
    )

    ax1.set_xticks(pcts)
    ax1.set_xticklabels([f"{p}%" for p in pcts], fontsize=9.2, fontweight="bold")
    ax1.set_xlim(20, 105)
    ax1.set_ylim(0.45, 1.07)
    ax1.set_xlabel("Observed Prefix Fraction of Interaction Events (No Later-Turn Information)", fontsize=9.6, fontweight="bold")
    ax1.set_ylabel("5-Fold Stratified CV Score", fontsize=9.6, fontweight="bold")
    ax1.set_title(f"(a) Early-Prefix Failure Prediction (Dedup $N = {n_eval:,}$)", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left", ncol=2, fontsize=7.6, framealpha=0.95)

    # Panel (b): Multi-category cascade amplification among failing traces
    casc = nov["experiment_2_cascade_amplification"]
    cv = casc["cv_cascade_detection"]
    glmm = casc["glmm"]
    n_fail_c = int(casc["n_failing"])
    m_pos = glmm["multi_cat_ge2"]["n_pos"]
    m_neg = glmm["multi_cat_ge2"]["n_neg"]
    t_pos = glmm["triple_cat_eq3"]["n_pos"]
    t_neg = glmm["triple_cat_eq3"]["n_neg"]
    r_b = glmm["multi_cat_ge2"]["all_betas"]["R_dyad"]
    r_q = glmm["multi_cat_ge2"]["all_q"]["R_dyad"]
    c_b = glmm["triple_cat_eq3"]["all_betas"]["C_btw"]
    c_q = glmm["triple_cat_eq3"]["all_q"]["C_btw"]

    groups = [
        f"Multi-Category\n($\\geq 2$ cats, $n={m_pos}$ vs. ${m_neg}$)\nGLMM: $R_m^2={glmm['multi_cat_ge2']['R2_m']:.3f}$,\n$R_{{dyad}}$ $\\beta={r_b:+.3f}$ ($q={r_q:.3f}$)",
        f"Three-Category Failures\n($3$ cats, $n={t_pos}$ vs. ${t_neg}$)\nGLMM: $R_m^2={glmm['triple_cat_eq3']['R2_m']:.3f}$,\n$C_{{btw}}$ $\\beta={c_b:+.3f}$ ($q={c_q:.3f}$)",
    ]
    x = np.arange(len(groups))
    w = 0.20

    b1_f1_c = [cv["multi_cat_ge2"]["b1_f1"], cv["triple_cat_eq3"]["b1_f1"]]
    m3_f1_c = [cv["multi_cat_ge2"]["m3_f1"], cv["triple_cat_eq3"]["m3_f1"]]
    b1_auc_c = [cv["multi_cat_ge2"]["b1_auc"], cv["triple_cat_eq3"]["b1_auc"]]
    m3_auc_c = [cv["multi_cat_ge2"]["m3_auc"], cv["triple_cat_eq3"]["m3_auc"]]

    rects1 = ax2.bar(x - 1.5 * w, b1_f1_c, w, label="B1 Volume: F1", color="#94a3b8", edgecolor="#0f172a", lw=0.8)
    rects2 = ax2.bar(x - 0.5 * w, m3_f1_c, w, label="M3 Topology: F1", color="#1d4ed8", edgecolor="#0f172a", lw=0.8)
    rects3 = ax2.bar(x + 0.5 * w, b1_auc_c, w, label="B1 Volume: AUROC", color="#cbd5e1", edgecolor="#0f172a", lw=0.8, hatch="//")
    rects4 = ax2.bar(x + 1.5 * w, m3_auc_c, w, label="M3 Topology: AUROC", color="#0284c7", edgecolor="#0f172a", lw=0.8, hatch="//")

    for bars in (rects1, rects2, rects3, rects4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2.axhline(0.50, color="#64748b", ls=":", lw=1.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=8.4, fontweight="bold")
    ax2.set_ylim(0.0, 1.02)
    ax2.set_ylabel("5-Fold CV Score (Failing Traces Only)", fontsize=9.6, fontweight="bold")
    ax2.set_title(f"(b) Multi-Category Failures ($N = {n_fail_c:,}$ Failing Traces)", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=8.0, ncol=2, framealpha=0.95)

    plt.tight_layout(pad=0.9)
    plt.savefig(FIG_DIR / "Figure7_Anytime_Cascades.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figure8(nov: Dict[str, Any], ext: Dict[str, Any], emp: Dict[str, Any]) -> None:
    """Figure 8: (a) Confidence-Routed Hybrid Triage Pareto; (b) Stronger Baselines & Who&When."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.4), dpi=300)

    # Panel (a): Hybrid Triage Pareto Curve
    pareto = nov["experiment_3_baselines_and_triage"]["hybrid_triage_pareto"]
    c_tfidf = pareto["M3_plus_TFIDF"]
    c_ms = pareto["M3_plus_MultiScaleText"]

    xs = [p["escalated_pct"] for p in c_ms]
    f1_ms = [p["cat_f1"] for p in c_ms]
    auc_ms = [p["cat_auc"] for p in c_ms]
    f1_tf = [p["cat_f1"] for p in c_tfidf]

    ax1.plot(xs, f1_ms, marker="o", lw=2.4, color="#1d4ed8", label="Triage: M3 -> M3+MultiScaleText (Cat F1)")
    ax1.plot(xs, f1_tf, marker="^", lw=1.9, ls="--", color="#0284c7", label="Triage: M3 -> M3+TFIDF (Cat F1)")
    ax1.axhline(f1_ms[-1], color="#64748b", ls=":", lw=1.4, label=f"100% Semantic Ceiling ({f1_ms[-1]:.3f} F1)")

    # Highlight 30% escalation operating point
    idx_30 = 3
    y_min = min(min(f1_ms), min(f1_tf)) - 0.005
    y_max = max(max(f1_ms), max(f1_tf)) + 0.006
    ax1.scatter([xs[idx_30]], [f1_ms[idx_30]], s=110, color="#dc2626", zorder=5, edgecolor="#0f172a", lw=1.2)
    ax1.annotate(
        f"30% Escalation Point\nCat F1 = {f1_ms[idx_30]:.3f} (AUC = {auc_ms[idx_30]:.3f})\n70% Semantic Calls Saved",
        xy=(xs[idx_30], f1_ms[idx_30]),
        xytext=(38, y_min + 0.35 * (y_max - y_min)),
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.4),
        fontsize=8.2, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff1f2", edgecolor="#dc2626", lw=1.0),
    )

    ax1.set_xlim(-3, 103)
    ax1.set_ylim(y_min, y_max)
    ax1.set_xlabel("Traces Escalated to Semantic Tier (% Lowest-Margin Predictions)", fontsize=9.4, fontweight="bold")
    ax1.set_ylabel("Macro-Category F1 (5-Fold OOF)", fontsize=9.4, fontweight="bold")
    ax1.set_title("(a) Confidence-Routed Hybrid Triage Curve", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.95)

    # Panel (b): Stronger Baselines + Who&When External Validation
    b = nov["experiment_3_baselines_and_triage"]
    who = ext["who_and_when_external"]

    labels = [
        "B3: Neural\nText MLP",
        "G2: PyTorch\n2L GIN",
        "G1: Spectral\n+ Motifs",
        "M3: MAST-Graph\n(Zero-Text)",
        "Who&When\nAlg-Gen Top-1",
        "Who&When\nCombined Top-1",
    ]
    n_eval = int(nov.get("n_unique_eval", emp["metadata"]["n_unique_nonempty"]))
    m3_emp = emp["rq3"]["M3"]
    vals = [
        b["B3_neural_text_mlp128"]["cat_f1"],
        b["G2_pytorch_gin"]["cat_f1"],
        b["G1_spectral_motif"]["cat_f1"],
        m3_emp["cat_f1_mean"],
        who["Algorithm-Generated"]["who_top1_acc"],
        who["Combined"]["who_top1_acc"],
    ]
    sec_vals = [
        b["B3_neural_text_mlp128"]["lofog_cat_f1"],
        b["G2_pytorch_gin"]["lofog_cat_f1"],
        b["G1_spectral_motif"]["lofog_cat_f1"],
        m3_emp["lofog_cat_f1_mean"],
        who["Algorithm-Generated"]["who_top1_random_baseline"],
        who["Combined"]["who_top1_random_baseline"],
    ]

    x = np.arange(len(labels))
    w = 0.34
    bars1 = ax2.bar(x - w / 2, vals, w, color=["#64748b", "#0284c7", "#0ea5e9", "#1d4ed8", "#15803d", "#16a34a"],
                    edgecolor="#0f172a", lw=0.8, label="Primary Metric (5-Fold Cat F1 / Zero-Shot Who Top-1)")
    bars2 = ax2.bar(x + w / 2, sec_vals, w, color=["#cbd5e1", "#bae6fd", "#e0f2fe", "#93c5fd", "#bbf7d0", "#dcfce7"],
                    edgecolor="#0f172a", lw=0.8, hatch="//", label="Generalization / Baseline (LOFOG Cat F1 / Random Top-1)")

    for bar in bars1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    for bar in bars2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#334155")

    ax2.axvline(3.5, color="#475569", ls="--", lw=1.4)
    ax2.text(1.5, 0.875, f"MAST-Data Baselines (Dedup N={n_eval:,})", ha="center", fontsize=8.3, fontweight="bold", color="#1e3a8a")
    ax2.text(4.5, 0.85, "External Who&When\n(Zero-Shot Culprit Ranking)", ha="center", fontsize=8.2, fontweight="bold", color="#166534")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.8, fontweight="bold")
    ax2.set_ylim(0.0, 1.09)
    ax2.set_ylabel("F1 / Top-1 Attribution Accuracy", fontsize=9.4, fontweight="bold")
    ax2.set_title("(b) Learned Baselines & External Human-Annotated Transfer", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(loc="upper center", ncol=1, fontsize=7.6, framealpha=0.95)

    plt.tight_layout(pad=0.9)
    plt.savefig(FIG_DIR / "Figure8_Triage_And_External.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#334155"
    plt.rcParams["axes.linewidth"] = 1.0

    emp = load_json(REPO_ROOT / "data" / "mast_graph_empirical_results.json")
    nov = load_json(REPO_ROOT / "data" / "mast_graph_novelty_results.json")
    ext = load_json(REPO_ROOT / "data" / "mast_graph_tier2_external_results.json")

    polish_figure2(emp)
    make_figure7(nov, emp)
    make_figure8(nov, ext, emp)
    print("Generated Figure2_Topologies.png, Figure7_Anytime_Cascades.png, Figure8_Triage_And_External.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
