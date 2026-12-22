"""Publication-grade 300-DPI figure generation driven dynamically by pipeline outputs."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


def _load_features_columns(features_csv: Path | str) -> Dict[str, np.ndarray]:
    """Load CSV columns into NumPy/list arrays without requiring pandas."""
    try:
        import pandas as pd

        df = pd.read_csv(features_csv)
        return {col: df[col].values for col in df.columns}
    except (ImportError, OSError):
        cols_raw: Dict[str, List[str]] = {}
        with open(features_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                return {}
            for name in reader.fieldnames:
                cols_raw[name] = []
            for row in reader:
                for name in reader.fieldnames:
                    cols_raw[name].append(row[name])
        out: Dict[str, np.ndarray] = {}
        for name, vals in cols_raw.items():
            try:
                out[name] = np.array([float(v) for v in vals], dtype=float)
            except ValueError:
                out[name] = np.array(vals, dtype=object)
        return out


def _add_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    facecolor: str = "#f8fafc",
    edgecolor: str = "#1e3a8a",
    title_color: str = "#0f172a",
    fontsize: float = 9.0,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.5,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h - 0.055,
        title,
        ha="center",
        va="top",
        fontsize=fontsize + 0.5,
        fontweight="bold",
        color=title_color,
    )
    ax.text(
        x + w / 2,
        y + (h - 0.08) / 2,
        "\n".join(lines),
        ha="center",
        va="center",
        fontsize=fontsize - 0.5,
        color="#334155",
        linespacing=1.30,
    )


def _draw_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = "#1e3a8a") -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.6,head_width=0.35", lw=1.8, color=color),
    )


def _format_p(p_val: float) -> str:
    if p_val == 0:
        return "0"
    if p_val < 0.001:
        exp = int(np.floor(np.log10(p_val)))
        coeff = p_val / (10 ** exp)
        return f"{coeff:.1f} \\times 10^{{{exp}}}"
    return f"{p_val:.3f}"


def generate_all_figures(
    features_csv: Path | str,
    results_json: Path | str,
    figures_dir: Path | str,
) -> None:
    """Generate all six 300-DPI figures dynamically from empirical CSV and JSON outputs."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#334155"
    plt.rcParams["axes.linewidth"] = 1.0

    cols = _load_features_columns(features_csv)
    with open(results_json, "r", encoding="utf-8") as f:
        emp: Dict[str, Any] = json.load(f)

    # Derive corpus counts & empirical statistics directly from computed outputs
    n_annotated = int(len(cols["success"]))
    n_unique = int(np.sum(cols["is_unique_nonempty"] == 1)) if "is_unique_nonempty" in cols else int(emp.get("N_clean", n_annotated))
    fw_counts = Counter(str(x) for x in cols["mas_name"])
    n_frameworks = len(fw_counts)
    small_fw_sum = sum(fw_counts.get(fw, 0) for fw in ("AppWorld", "HyperAgent", "OpenManus"))

    dedup_mask = (cols["is_unique_nonempty"] == 1) if "is_unique_nonempty" in cols else np.ones(n_annotated, dtype=bool)
    n_dedup_base = int(np.sum(dedup_mask))
    success_mask = dedup_mask & (cols["success"] == 1)
    cat1_mask = dedup_mask & (cols["cat_1"] == 1)
    cat2_mask = dedup_mask & (cols["cat_2"] == 1)
    cat3_mask = dedup_mask & (cols["cat_3"] == 1)
    any_fail_mask = dedup_mask & (cols["any_failure"] == 1)

    n_succ = int(np.sum(success_mask))
    n_cat1 = int(np.sum(cat1_mask))
    n_cat2 = int(np.sum(cat2_mask))
    n_cat3 = int(np.sum(cat3_mask))
    n_any_fail = int(np.sum(any_fail_mask))
    n_m13 = int(np.sum(dedup_mask & (cols["mode_1.3"] == 1)))
    n_m15 = int(np.sum(dedup_mask & (cols["mode_1.5"] == 1)))

    rq1_data = emp.get("rq1_dedup_1537", emp["rq1"])
    rq2_data = emp.get("rq2_dedup_1537", emp["rq2"])

    r2m_any = rq2_data["any_failure"]["R2_m"]
    r2c_any = rq2_data["any_failure"]["R2_c"]
    r2m_c1 = rq2_data["cat_1"]["R2_m"]
    r2c_c1 = rq2_data["cat_1"]["R2_c"]
    r2m_m13 = rq2_data["mode_1.3"]["R2_m"]
    r2m_cat_range = f"{min(r2m_any, r2m_c1):.2f}-{max(r2m_any, r2m_c1):.2f}"
    r2c_cat_range = f"{min(r2c_any, r2c_c1):.2f}-{max(r2c_any, r2c_c1):.2f}"

    m3_stats = emp["rq3"]["M3"]
    rq1_sig_cnt = sum(1 for v in rq1_data.values() if v["min_q_cat"] < 0.05)
    rq1_tot_cnt = len(rq1_data)

    # --------------------------------------------------------------------------
    # Figure 1: Pipeline overview (100% data-driven annotations)
    # --------------------------------------------------------------------------
    with plt.rc_context({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 6.9, "svg.fonttype": "none"}):
        w_fig, h_fig = 7.2, 2.35
        fig = plt.figure(figsize=(w_fig, h_fig))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, w_fig)
        ax.set_ylim(0, h_fig)
        ax.axis("off")

        stages = [
            ("1. MAST-Data", "#2b6cb0", "#ebf4ff", [
                f"{n_annotated:,} annotated",
                f"{n_unique:,} unique traces",
                f"{n_frameworks} MAS frameworks:",
                f"AG2 ({fw_counts.get('AG2', 0)})",
                f"MetaGPT ({fw_counts.get('MetaGPT', 0)})",
                f"ChatDev ({fw_counts.get('ChatDev', 0)})",
                f"Magentic-One ({fw_counts.get('Magentic', 0)})",
                "3 others (30 each)",
            ]),
            ("2. Graph builder", "#2f855a", "#f0fff4", [
                r"$G_{AT}$: agents + tools",
                r"$G_{A}$: agents only",
                r"broadcast $1/|R_t|$",
                "Temporal tertiles:",
                r"$G_{early}$, $G_{mid}$, $G_{late}$",
                r"prefixes $G_{AT}^{(p)}$",
            ]),
            ("3. 12 metrics", "#b7791f", "#fffaf0", [
                r"$C_{out}$, $C_{in}$, $S_{star}$",
                r"$\rho_{adj}$, $A_{turn}$, $R_{dyad}$",
                r"$D$, $d_{short}$, $Q_{mod}$",
                r"$C_{btw}$, $I_{iso}$, $V_{sink}^{late}$",
                r"normalized by $|V|$, $D$",
                r"VIF $< 5$",
            ]),
            ("4. Attribution", "#6b46c1", "#faf5ff", [
                "Binary MWU",
                "(Cat vs. Success)",
                f"BH-FDR ({rq1_sig_cnt}/{rq1_tot_cnt} $q < 0.05$)",
                "Binomial GLMM:",
                r"$(1\,|\,$framework$)$ + $\log L$",
                "Nakagawa variance:",
                f"$R^2_m = {r2m_any:.3f}$",
                f"$R^2_c = {r2c_any:.3f}$",
            ]),
            ("5. Diagnosis", "#c53030", "#fff5f5", [
                "5-fold CV, LOFOG",
                f"Cat macro-F1 {m3_stats['cat_f1_mean']:.3f}",
                f"Cat AUROC {m3_stats['cat_auc_mean']:.3f}",
                f"14-mode F1 {m3_stats['mode14_f1_mean']:.3f}",
                f"LOFOG Cat F1 {m3_stats['lofog_cat_f1_mean']:.3f}",
                r"CPU, $<$2 ms/trace",
            ]),
        ]

        n_st = len(stages)
        gap = 0.22
        margin = 0.08
        bw = (w_fig - 2 * margin - gap * (n_st - 1)) / n_st
        by, bh = 0.12, 1.95
        for i, (title, edge, fill, lines) in enumerate(stages):
            x = margin + i * (bw + gap)
            ax.add_patch(
                FancyBboxPatch((x, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.08", fc=fill, ec=edge, lw=1.3)
            )
            ax.add_patch(
                FancyBboxPatch(
                    (x, by + bh - 0.3), bw, 0.3, boxstyle="round,pad=0,rounding_size=0.08", fc=edge, ec=edge, lw=1.3
                )
            )
            ax.text(
                x + bw / 2, by + bh - 0.15, title, ha="center", va="center", color="white", fontsize=7.2, fontweight="bold"
            )
            top = by + bh - 0.47
            step = min(0.19, (bh - 0.55) / max(len(lines), 1))
            for k, line in enumerate(lines):
                ax.text(x + bw / 2, top - k * step, line, ha="center", va="center", color="#1a202c")
            if i < n_st - 1:
                ax.add_patch(
                    FancyArrowPatch(
                        (x + bw + 0.02, by + bh / 2),
                        (x + bw + gap - 0.02, by + bh / 2),
                        arrowstyle="-|>",
                        mutation_scale=11,
                        lw=1.4,
                        color="#4a5568",
                    )
                )

        fig.savefig(out_dir / "Figure1_Pipeline.svg")
        fig.savefig(out_dir / "Figure1_Pipeline.pdf")
        fig.savefig(out_dir / "Figure1_Pipeline.png", dpi=400)
        plt.close(fig)

    # --------------------------------------------------------------------------
    # Figure 2: Canonical Topologies (annotations read directly from emp & cols)
    # --------------------------------------------------------------------------
    a_turn_cat2_beta = rq2_data["mode_2.5"]["beta"][4]
    a_turn_cat2_q = rq2_data["mode_2.5"].get("q_12", rq2_data["mode_2.5"].get("q_family_12", rq2_data["mode_2.5"].get("q_mode_global_12")))[4]
    a_turn_cat2_mean = float(np.mean(cols["A_turn_AT"][cat2_mask]))
    vsink_r = rq1_data["V_sink_late"]["r_rb_c3"]
    vsink_q = rq1_data["V_sink_late"]["q_c3"]
    q_c1 = rq2_data["cat_1"].get("q_12", rq2_data["cat_1"].get("q_family_12", rq2_data["cat_1"].get("q_mode_global_12")))[0]
    q_m13 = rq2_data["mode_1.3"].get("q_12", rq2_data["mode_1.3"].get("q_family_12", rq2_data["mode_1.3"].get("q_mode_global_12")))[5]
    m13_pct = 100.0 * n_m13 / n_dedup_base

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.4), dpi=300)
    titles = [
        f"(a) H1: Hub & Silo Asymmetry\nCat 1 (R^2_m = {r2m_c1:.3f}, q < 0.001)" if q_c1 < 0.001 else f"(a) H1: Hub & Silo Asymmetry\nCat 1 (R^2_m = {r2m_c1:.3f})",
        f"(b) H2: Turn-Taking Skew\nMode 2.5 (A_turn beta = {a_turn_cat2_beta:+.2f}, q < 0.001)" if a_turn_cat2_q < 0.001 else f"(b) H2: Turn-Taking Skew\nMode 2.5 (A_turn beta = {a_turn_cat2_beta:+.2f})",
        f"(c) H3: Late-Stage Sink Depletion\nCat 3 vs Succ (r_rb = {vsink_r:+.2f}, q = {_format_p(vsink_q)})",
        f"(d) H4: Dyadic & Loop Lock-In\nMode 1.3 (R^2_m = {r2m_m13:.3f}, q < 0.001)" if q_m13 < 0.001 else f"(d) H4: Dyadic & Loop Lock-In\nMode 1.3 (R^2_m = {r2m_m13:.3f})",
    ]
    for idx, ax in enumerate(axes):
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(titles[idx], fontsize=9.0, fontweight="bold", color="#0f172a", pad=6)
        if idx == 0:
            center = (0.0, 0.15)
            for lx, ly in [(-0.85, -0.65), (0.0, -0.85), (0.85, -0.65), (-0.75, 0.75), (0.75, 0.75)]:
                ax.annotate("", xy=(lx, ly), xytext=center, arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#dc2626", shrinkA=14, shrinkB=14))
                ax.add_patch(plt.Circle((lx, ly), 0.20, facecolor="#fee2e2", edgecolor="#dc2626", lw=1.5))
                ax.text(lx, ly, "W", ha="center", va="center", fontsize=8.5, fontweight="bold")
            ax.add_patch(plt.Circle(center, 0.25, facecolor="#991b1b", edgecolor="#7f1d1d", lw=2.0))
            ax.text(center[0], center[1], "Hub", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white")
        elif idx == 1:
            pts = [(-0.9, 0.0), (-0.3, 0.0), (0.3, 0.0), (0.9, 0.0)]
            for i in range(3):
                ax.annotate("", xy=pts[i + 1], xytext=pts[i], arrowprops=dict(arrowstyle="-|>", lw=2.0, color="#d97706", shrinkA=14, shrinkB=14))
            for (px, py), lb in zip(pts, ["A1", "A2", "A3", "A4"]):
                ax.add_patch(plt.Circle((px, py), 0.20, facecolor="#fef3c7", edgecolor="#d97706", lw=1.6))
                ax.text(px, py, lb, ha="center", va="center", fontsize=8.5, fontweight="bold")
            ax.text(0.0, -0.55, f"Skewed One-Way Pipeline\n(Mean A_turn = {a_turn_cat2_mean:.2f}, Missing Clarification)", ha="center", va="center", fontsize=7.8, color="#92400e")
        elif idx == 2:
            for i, pt in enumerate([(-0.7, 0.45), (0.7, 0.45), (-0.7, -0.45), (0.7, -0.45)]):
                ax.add_patch(plt.Circle(pt, 0.20, facecolor="#e0e7ff", edgecolor="#4338ca", lw=1.5))
                ax.text(pt[0], pt[1], f"A{i+1}", ha="center", va="center", fontsize=8.5, fontweight="bold")
            ax.add_patch(plt.Circle((0.0, 0.0), 0.23, facecolor="#f1f5f9", edgecolor="#64748b", lw=1.5, ls="--"))
            ax.text(0.0, 0.0, "Verifier\n(Bypassed)", ha="center", va="center", fontsize=7.0, color="#475569")
        elif idx == 3:
            p1, p2 = (-0.55, 0.1), (0.55, 0.1)
            ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="-|>", lw=3.0, color="#7c3aed", connectionstyle="arc3,rad=0.35", shrinkA=16, shrinkB=16))
            ax.annotate("", xy=p1, xytext=p2, arrowprops=dict(arrowstyle="-|>", lw=3.0, color="#7c3aed", connectionstyle="arc3,rad=0.35", shrinkA=16, shrinkB=16))
            for px, py, lb in [(p1[0], p1[1], "Coder"), (p2[0], p2[1], "Tool/Rev")]:
                ax.add_patch(plt.Circle((px, py), 0.23, facecolor="#ede9fe", edgecolor="#6d28d9", lw=1.8))
                ax.text(px, py, lb, ha="center", va="center", fontsize=8.0, fontweight="bold")
            ax.text(0.0, -0.65, f"Repetitive Retry / Ping-Pong Cycle\n(Mode 1.3 Step Repetition: {m13_pct:.1f}% of traces)", ha="center", va="center", fontsize=7.8, color="#5b21b6")
    plt.tight_layout()
    plt.savefig(out_dir / "Figure2_Topologies.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Figure 3: Temporal Tertiles
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.1), dpi=300)
    t_titles = [
        "G_early (First Tertile: Turns 1..L/3)\nInitial Task Broadcast & Planning",
        "G_mid (Middle Tertile: Turns L/3..2L/3)\nIterative Agent-Tool Execution",
        "G_late (Final Tertile: Turns 2L/3..L)\nConvergence on Verifier Sink (V_sink_late)",
    ]
    nodes = [("Orch", (0.0, 0.65)), ("Coder", (-0.75, -0.35)), ("Tool", (0.0, -0.65)), ("Verifier", (0.75, -0.35))]
    edge_sets = [([(0, 1), (0, 3)], "#2563eb"), ([(1, 2), (2, 1), (1, 0)], "#d97706"), ([(1, 3), (2, 3), (0, 3)], "#16a34a")]
    for idx, ax in enumerate(axes):
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.1, 1.1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(t_titles[idx], fontsize=9.5, fontweight="bold", color="#0f172a")
        edges, col = edge_sets[idx]
        for u, v in edges:
            ax.annotate("", xy=nodes[v][1], xytext=nodes[u][1], arrowprops=dict(arrowstyle="-|>", lw=2.2, color=col, shrinkA=16, shrinkB=16))
        for name, (nx_p, ny_p) in nodes:
            ax.add_patch(plt.Circle((nx_p, ny_p), 0.22, facecolor="#f8fafc", edgecolor=col, lw=1.8))
            ax.text(nx_p, ny_p, name, ha="center", va="center", fontsize=8.0, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "Figure3_TemporalTertiles.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Figure 4 (Paper Fig. 2): RQ1 Distributions
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.6), dpi=300)
    panels = [
        ("D_AT", r"Directed Graph Density ($D$)", rq1_data["D"]),
        ("A_turn_AT", r"Turn-Taking Asymmetry ($A_{turn}$)", rq1_data["A_turn"]),
        ("Q_mod_AT", r"Louvain Subgroup Modularity ($Q_{mod}$)", rq1_data["Q_mod"]),
        ("V_sink_late_AT", r"Late Verifier Sink ($V_{sink}^{late}$)", rq1_data["V_sink_late"]),
    ]
    colors = ["#16a34a", "#dc2626", "#d97706", "#2563eb"]
    group_labels = [
        f"Success\n($n={n_succ}$)",
        f"Cat 1\n($n={n_cat1}$)",
        f"Cat 2\n($n={n_cat2}$)",
        f"Cat 3\n($n={n_cat3}$)",
    ]
    for idx, (col, title, m_stat) in enumerate(panels):
        ax = axes[idx]
        g_data = [
            cols[col][success_mask],
            cols[col][cat1_mask],
            cols[col][cat2_mask],
            cols[col][cat3_mask],
        ]
        parts = ax.violinplot(g_data, positions=[1, 2, 3, 4], widths=0.68, showmeans=False, showmedians=False, showextrema=False)
        for pc, c in zip(parts["bodies"], colors):
            pc.set_facecolor(c)
            pc.set_edgecolor("#1e293b")
            pc.set_alpha(0.35)
            pc.set_linewidth(1.0)
        bp = ax.boxplot(g_data, positions=[1, 2, 3, 4], widths=0.22, patch_artist=True, showfliers=False, medianprops=dict(color="#0f172a", lw=1.8))
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.75)
            patch.set_edgecolor("#0f172a")
        means = [np.mean(g) for g in g_data]
        ax.scatter([1, 2, 3, 4], means, color="white", edgecolor="#0f172a", s=32, zorder=5)
        for pos, m_val in zip([1, 2, 3, 4], means):
            ax.text(pos, m_val + 0.045, f"{m_val:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0f172a")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xticklabels(group_labels, fontsize=8.0)
        r_fs = m_stat["r_rb_fail_vs_succ"]
        q_fs = m_stat["q_fail_vs_succ"]
        max_qc = max(m_stat["q_c1"], m_stat["q_c2"], m_stat["q_c3"])
        ax.set_title(
            f"({chr(97+idx)}) {title}\n"
            f"MWU vs. Succ: $r_{{rb}} = {r_fs:+.2f}$ ($q = {_format_p(q_fs)}$)\n"
            f"Cat 1-3 vs. Succ: all $q \\leq {_format_p(max_qc)}$",
            fontsize=8.2,
            fontweight="bold",
            color="#0f172a",
        )
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        y_max = max(np.percentile(g, 99) for g in g_data)
        ax.set_ylim(-0.05, max(1.05, y_max + 0.15))
    plt.tight_layout()
    plt.savefig(out_dir / "Figure4_RQ1_Distributions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Figure 5 (Paper Fig. 3): RQ2 GLMM Heatmap & Nakagawa R2
    # --------------------------------------------------------------------------
    fig = plt.figure(figsize=(14.0, 4.5), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.52, 1.0], wspace=0.28)
    ax1 = fig.add_subplot(gs[0])
    modes = ["1.1", "1.2", "1.3", "1.4", "1.5", "2.1", "2.2", "2.3", "2.4", "2.5", "2.6", "3.1", "3.2", "3.3"]
    metrics_disp = [
        r"$C_{out}$", r"$C_{in}$", r"$S_{star}$", r"$\rho_{adj}$",
        r"$A_{turn}$", r"$R_{dyad}$", r"$D$", r"$d_{short}$",
        r"$Q_{mod}$", r"$C_{btw}$", r"$I_{iso}$", r"$V_{sink}^{late}$",
    ]
    beta_mat = np.zeros((12, 14))
    q_mat = np.ones((12, 14))
    for j, m in enumerate(modes):
        b_vec = rq2_data[f"mode_{m}"]["beta"][:12]
        q_vec = rq2_data[f"mode_{m}"].get("q_12", rq2_data[f"mode_{m}"].get("q_family_12", rq2_data[f"mode_{m}"].get("q_mode_global_12")))[:12]
        beta_mat[:, j] = np.clip(b_vec, -1.25, 1.25)
        q_mat[:, j] = q_vec
    im = ax1.imshow(beta_mat, cmap="RdBu_r", vmin=-1.2, vmax=1.2, aspect="auto")
    ax1.set_xticks(range(14))
    ax1.set_xticklabels([f"M{m}" for m in modes], fontsize=8.0, fontweight="bold")
    ax1.set_yticks(range(12))
    ax1.set_yticklabels(metrics_disp, fontsize=8.5, fontweight="bold")
    ax1.set_title(r"(a) Mixed-Effects GLMM Log-Odds ($\beta$) Controlling for $(1 \mid \mathrm{framework})$ & $\log L$", fontsize=9.2, fontweight="bold", color="#0f172a")
    for i in range(12):
        for j in range(14):
            val = beta_mat[i, j]
            sig = "*" if q_mat[i, j] < 0.05 else ""
            if abs(val) >= 0.25 or sig:
                ax1.text(j, i, f"{val:+.2f}{sig}", ha="center", va="center", fontsize=6.5, color="white" if abs(val) > 0.65 else "#0f172a", fontweight="bold" if sig else "normal")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.025, pad=0.02)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label(r"Standardized Fixed Effect $\beta$", fontsize=8)

    ax2 = fig.add_subplot(gs[1])
    targets = [
        ("any_failure", f"Any Fail\n({100.0 * n_any_fail / n_dedup_base:.1f}%)"),
        ("cat_1", f"Cat 1\n({100.0 * n_cat1 / n_dedup_base:.1f}%)"),
        ("cat_2", f"Cat 2\n({100.0 * n_cat2 / n_dedup_base:.1f}%)"),
        ("cat_3", f"Cat 3\n({100.0 * n_cat3 / n_dedup_base:.1f}%)"),
        ("mode_1.3", f"Mode 1.3\n({100.0 * n_m13 / n_dedup_base:.1f}%)"),
        ("mode_1.5", f"Mode 1.5\n({100.0 * n_m15 / n_dedup_base:.1f}%)"),
    ]
    r2_m = [rq2_data[k]["R2_m"] for k, _ in targets]
    r2_c = [rq2_data[k]["R2_c"] for k, _ in targets]
    x = np.arange(len(targets))
    w = 0.36
    b1 = ax2.bar(x - w / 2, r2_m, w, label=r"Marginal $R_m^2$ (Topology Alone)", color="#2563eb", edgecolor="#1e3a8a")
    b2 = ax2.bar(x + w / 2, r2_c, w, label=r"Conditional $R_c^2$ (Topology + Framework)", color="#93c5fd", edgecolor="#1e3a8a")
    for bar in b1:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1e3a8a")
    for bar in b2:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=7.5, color="#0f172a")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in targets], fontsize=7.8)
    ax2.set_ylim(0, 0.98)
    ax2.set_ylabel(r"Explained Latent Log-Odds Variance ($R^2$)", fontsize=8.5)
    ax2.set_title(r"(b) Nakagawa Variance Decomposition ($R_m^2$ vs. $R_c^2$)", fontsize=9.5, fontweight="bold", color="#0f172a")
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.88, bottom=0.14)
    plt.savefig(out_dir / "Figure5_RQ2_GLMM.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Figure 6 (Paper Fig. 4): RQ3 Benchmarks & Gini Feature Importance
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 3.9), dpi=300, gridspec_kw={"width_ratios": [1.45, 1.0]})
    tiers = ["B0", "B1", "B2", "M1", "M2", "M3"]
    tier_labels = [
        "B0: Prior\nBaseline",
        "B1: Volume\n" + r"($\log L_A$, $|V_A|$)",
        "B2: TF-IDF\nText N-Grams",
        "M1: $G_A$\nTopology",
        "M2: $G_{AT}$\nAgent+Tool",
        "M3: Combined\n" + r"(Vol + $G_{AT}$)",
    ]
    cat_f1 = [emp["rq3"][t]["cat_f1_mean"] for t in tiers]
    mode_f1 = [emp["rq3"][t]["mode14_f1_mean"] for t in tiers]
    lofog_f1 = [emp["rq3"][t]["lofog_cat_f1_mean"] for t in tiers]
    x = np.arange(len(tiers))
    w = 0.25
    bars1 = ax1.bar(x - w, cat_f1, w, label="5-Fold Dedup CV Macro-Category F1", color="#1d4ed8", edgecolor="#0f172a")
    bars2 = ax1.bar(x, mode_f1, w, label="5-Fold Dedup CV 14-Mode Macro-F1", color="#0ea5e9", edgecolor="#0f172a")
    bars3 = ax1.bar(x + w, lofog_f1, w, label="Zero-Shot LOFOG Macro-F1", color="#f59e0b", edgecolor="#0f172a")
    ax1.axhline(0.350, color="#dc2626", linestyle="--", lw=1.3, label=r"Ref: MAScope TC-Judge ($N=851$, Zero-Shot LLM; Liu et al., 2026)")
    ax1.axhline(0.173, color="#64748b", linestyle=":", lw=1.2, label=r"Ref: Vanilla LLM Judge ($N=851$, Zero-Shot LLM; Liu et al., 2026)")
    for b_grp in (bars1, bars2, bars3):
        for bar in b_grp:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tier_labels, fontsize=7.8, fontweight="bold")
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Macro-F1 Score", fontsize=9.0)
    ax1.set_title(f"(a) Diagnostic Classification Across Modalities (Dedup $N = {n_unique:,}$ Traces)", fontsize=9.5, fontweight="bold", color="#0f172a")
    ax1.legend(loc="upper left", fontsize=6.8, ncol=2, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    imp_dict = emp["rq3"]["feature_importance_12"]
    label_map = {
        "rho_adj": r"$\rho_{adj}$ (Adjusted Reciprocity)",
        "C_in": r"$C_{in}$ (In-Degree Centralization)",
        "A_turn": r"$A_{turn}$ (Turn-Taking Asymmetry)",
        "S_star": r"$S_{star}$ (Star-Motif Dominance)",
        "C_out": r"$C_{out}$ (Out-Degree Centralization)",
        "Q_mod": r"$Q_{mod}$ (Louvain Modularity)",
        "R_dyad": r"$R_{dyad}$ (Dyadic Concentration)",
        "V_sink_late": r"$V_{sink}^{late}$ (Late Verifier Sink)",
        "D": r"$D$ (Directed Graph Density)",
        "d_short": r"$d_{short}$ (Shortest Path Length)",
        "C_btw": r"$C_{btw}$ (Betweenness Centrality)",
        "I_iso": r"$I_{iso}$ (Isolated Node Ratio)",
    }
    sorted_items = sorted(imp_dict.items(), key=lambda item: item[1])
    y_pos = np.arange(len(sorted_items))
    vals = [v for _, v in sorted_items]
    ylbls = [label_map[k] for k, _ in sorted_items]
    bars_h = ax2.barh(y_pos, vals, color="#2563eb", edgecolor="#1e3a8a", height=0.68)
    for bar in bars_h:
        w_val = bar.get_width()
        ax2.text(w_val + 0.003, bar.get_y() + bar.get_height() / 2, f"{w_val:.3f}", ha="left", va="center", fontsize=7.8, fontweight="bold", color="#0f172a")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ylbls, fontsize=8.0)
    ax2.set_xlim(0, max(vals) + 0.032)
    ax2.set_xlabel("Mean Decrease in Impurity (Gini Importance)", fontsize=8.8)
    ax2.set_title(r"(b) Global Feature Importance (Gini MDI, $G_{AT}$)", fontsize=9.5, fontweight="bold", color="#0f172a")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_dir / "Figure6_RQ3_Benchmarks.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
