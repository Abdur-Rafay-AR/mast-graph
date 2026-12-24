#!/usr/bin/env python3
"""Regenerate PeerJ subfigures Fig4sub_a.png, Fig5sub_a.png, and Fig6sub_a.png.

Addresses reviewer/quality-check refinements:
- Enlarged, crisp typography in Figures 4(a) (Fig4sub_a.png) and 5(a) (Fig5sub_a.png).
- Relabeled M3 in Figure 6(a) (Fig6sub_a.png) as Combined (Vol+Topo+Tok) instead of Topology.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
PEERJ_FIG_DIR = REPO_ROOT / "figures" / "peerj_figures"


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_fig4sub_a(emp: Dict[str, Any]) -> None:
    """Render Figure 4(a): GLMM fixed-effect beta heatmap with enlarged text."""
    rq2_data = emp.get("rq2_dedup_1537", emp["rq2"])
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
        q_vec = rq2_data[f"mode_{m}"].get(
            "q_global_12",
            rq2_data[f"mode_{m}"].get("q_mode_global_12", rq2_data[f"mode_{m}"].get("q_family_12")),
        )[:12]
        beta_mat[:, j] = np.clip(b_vec, -1.25, 1.25)
        q_mat[:, j] = q_vec

    fig, ax = plt.subplots(figsize=(9.6, 4.7), dpi=300)
    im = ax.imshow(beta_mat, cmap="RdBu_r", vmin=-1.2, vmax=1.2, aspect="auto")

    ax.set_xticks(range(14))
    ax.set_xticklabels([f"M{m}" for m in modes], fontsize=10.5, fontweight="bold")
    ax.set_yticks(range(12))
    ax.set_yticklabels(metrics_disp, fontsize=11.5, fontweight="bold")
    ax.tick_params(axis="both", length=4, width=1.0)

    for i in range(12):
        for j in range(14):
            val = beta_mat[i, j]
            sig = "*" if q_mat[i, j] < 0.05 else ""
            if abs(val) >= 0.25 or sig:
                ax.text(
                    j, i, f"{val:+.2f}{sig}",
                    ha="center", va="center",
                    fontsize=8.7,
                    color="white" if abs(val) > 0.65 else "#0f172a",
                    fontweight="bold" if sig else "normal",
                )

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.ax.tick_params(labelsize=10.0)
    cbar.set_label(r"Standardized Fixed Effect $\beta$", fontsize=11.0, fontweight="bold")

    plt.tight_layout(pad=0.6)
    fig.savefig(PEERJ_FIG_DIR / "Fig4sub_a.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig5sub_a(emp: Dict[str, Any]) -> None:
    """Render Figure 5(a): Matched RF benchmarks with enlarged text."""
    rq3 = emp["rq3"]
    # Use exact matched-RF values matching Table 3 (split-local TF-IDF LOFOG = 0.576 for B2 RF)
    tiers = [
        ("B0:\nPrior", rq3["B0"]["cat_f1_mean"], rq3["B0"]["mode14_f1_mean"], rq3["B0"]["lofog_cat_f1_mean"]),
        ("B1-2 (RF):\nAgent Vol", rq3["B1_2_RF"]["cat_f1_mean"], rq3["B1_2_RF"]["mode14_f1_mean"], rq3["B1_2_RF"]["lofog_cat_f1_mean"]),
        ("B1-4 (RF):\nDual Vol", rq3["B1_4_RF"]["cat_f1_mean"], rq3["B1_4_RF"]["mode14_f1_mean"], rq3["B1_4_RF"]["lofog_cat_f1_mean"]),
        ("B1-6 (RF):\nVol + Len", rq3["B1_6_RF"]["cat_f1_mean"], rq3["B1_6_RF"]["mode14_f1_mean"], rq3["B1_6_RF"]["lofog_cat_f1_mean"]),
        ("B2 (RF):\nTF-IDF", rq3["B2_RF"]["cat_f1_mean"], rq3["B2_RF"]["mode14_f1_mean"], 0.576),
        ("M1:\n$G_A$ Topo", rq3["M1"]["cat_f1_mean"], rq3["M1"]["mode14_f1_mean"], rq3["M1"]["lofog_cat_f1_mean"]),
        ("M2:\n$G_{AT}$ Topo", rq3["M2"]["cat_f1_mean"], rq3["M2"]["mode14_f1_mean"], rq3["M2"]["lofog_cat_f1_mean"]),
        ("M3:\nVol + $G_{AT}$", rq3["M3"]["cat_f1_mean"], rq3["M3"]["mode14_f1_mean"], rq3["M3"]["lofog_cat_f1_mean"]),
    ]

    labels = [t[0] for t in tiers]
    cat_f1 = [t[1] for t in tiers]
    mode_f1 = [t[2] for t in tiers]
    lofog_f1 = [t[3] for t in tiers]

    fig, ax = plt.subplots(figsize=(9.6, 4.6), dpi=300)
    x = np.arange(len(tiers))
    w = 0.26

    bars1 = ax.bar(x - w, cat_f1, w, label="5-Fold Dedup CV Macro-Category F1", color="#1d4ed8", edgecolor="#0f172a", lw=0.9)
    bars2 = ax.bar(x, mode_f1, w, label="5-Fold Dedup CV 14-Mode Macro-F1", color="#0ea5e9", edgecolor="#0f172a", lw=0.9)
    bars3 = ax.bar(x + w, lofog_f1, w, label="Zero-Shot LOFOG Macro-F1", color="#f59e0b", edgecolor="#0f172a", lw=0.9)

    ax.axhline(0.350, color="#dc2626", linestyle="--", lw=1.5, label=r"Ref: MAScope TC-Judge ($N = 851$, Zero-Shot LLM)")
    ax.axhline(0.173, color="#64748b", linestyle=":", lw=1.4, label=r"Ref: Vanilla LLM Judge ($N = 851$, Zero-Shot LLM)")

    for b_grp in (bars1, bars2, bars3):
        for bar in b_grp:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.014,
                f"{h:.2f}", ha="center", va="bottom",
                fontsize=8.6, fontweight="bold", color="#0f172a",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8, fontweight="bold")
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Macro-F1 Score (Matched RF Protocol)", fontsize=11.0, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=9.0, ncol=2, frameon=True, framealpha=0.96, edgecolor="#cbd5e1")

    plt.tight_layout(pad=0.6)
    fig.savefig(PEERJ_FIG_DIR / "Fig5sub_a.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig6sub_a() -> None:
    """Render Figure 6(a): Retrospective prefix screening with M3 relabeled accurately."""
    pcts = [25, 33, 50, 75, 100]
    # Matches Table 5 Panel A exact numbers
    m3_f1 = [0.729, 0.731, 0.750, 0.751, 0.760]
    m3_sd = [0.015, 0.012, 0.018, 0.008, 0.016]
    m3_auc = [0.812, 0.821, 0.833, 0.838, 0.845]
    m3_mode = [0.437, 0.440, 0.441, 0.441, 0.456]
    b14_f1 = [0.716, 0.721, 0.736, 0.748, 0.749]
    pct_full_50 = 100.0 * m3_f1[2] / m3_f1[4]

    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=300)

    ax.errorbar(pcts, m3_f1, yerr=m3_sd, marker="o", lw=2.3, capsize=4, color="#1d4ed8",
                label="M3 Combined (Vol+Topo+Tok): Cat F1")
    ax.plot(pcts, m3_auc, marker="s", lw=2.2, ls="-.", color="#0284c7",
            label="M3 Combined (Vol+Topo+Tok): Cat AUROC")
    ax.plot(pcts, m3_mode, marker="^", lw=1.9, ls=":", color="#7c3aed",
            label="M3 Combined (Vol+Topo+Tok): 14-Mode F1")
    ax.plot(pcts, b14_f1, marker="D", lw=2.0, ls="--", color="#64748b",
            label="B1-4 Prefix Vol (Matched RF): Cat F1")

    ax.axvline(100, color="#dc2626", lw=1.8, ls="--", alpha=0.85)
    ax.axvspan(95.5, 103.5, color="#fee2e2", alpha=0.45)
    ax.text(
        94.0, 0.59,
        "Post-Hoc LLM Judges\n(EDGE / MAScope)\nRequire 100% Trace",
        ha="right", va="center", fontsize=8.2, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff1f2", edgecolor="#dc2626", lw=1.0),
    )

    ax.annotate(
        f"25% turns: {m3_f1[0]:.3f} F1\n(+{m3_f1[0]-b14_f1[0]:.3f} vs. B1-4 RF)",
        xy=(25, m3_f1[0]), xytext=(27, 0.645),
        arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.2),
        fontsize=8.1, fontweight="bold", color="#1e3a8a",
    )
    ax.annotate(
        f"50% turns: {m3_f1[2]:.3f} F1\n({pct_full_50:.1f}% of full-trace)",
        xy=(50, m3_f1[2]), xytext=(52, 0.905),
        arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.2),
        fontsize=8.1, fontweight="bold", color="#1e3a8a",
    )

    ax.set_xticks(pcts)
    ax.set_xticklabels([f"{p}%" for p in pcts], fontsize=9.4, fontweight="bold")
    ax.set_xlim(20, 105)
    ax.set_ylim(0.41, 1.09)
    ax.set_xlabel("Observed Prefix Fraction of Interaction Events (Completed Length $L_i$ Known)", fontsize=9.2, fontweight="bold")
    ax.set_ylabel("5-Fold Stratified CV Score", fontsize=9.6, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="upper left", ncol=2, fontsize=7.2, framealpha=0.96, edgecolor="#cbd5e1")

    plt.tight_layout(pad=0.6)
    fig.savefig(PEERJ_FIG_DIR / "Fig6sub_a.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#334155"
    plt.rcParams["axes.linewidth"] = 1.0
    PEERJ_FIG_DIR.mkdir(parents=True, exist_ok=True)

    emp = load_json(DATA_DIR / "mast_graph_empirical_results.json")
    make_fig4sub_a(emp)
    make_fig5sub_a(emp)
    make_fig6sub_a()
    print("Regenerated Fig4sub_a.png, Fig5sub_a.png, and Fig6sub_a.png in", PEERJ_FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
