#!/usr/bin/env python3
"""Unified CLI entrypoint for the MAST-Graph empirical and figure-generation pipeline.

Stages:
    extract  Parse raw MAS trace logs and extract dual-graph topological features.
    stats    Run RQ1, RQ2 (mixed-effects GLMM), RQ3 benchmarks, LOFOG, ablations,
             and counterfactual intervention evaluations.
    figures  Render all six publication-grade 300-DPI figures from CSV/JSON outputs.
    all      Execute extract -> stats -> figures sequentially.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from mast_graph.constants import MODES_14
from mast_graph.plotting import generate_all_figures

REPO_ROOT = Path(__file__).resolve().parent


def _load_raw_dataset(raw_json: Path) -> List[Dict[str, Any]]:
    if not raw_json.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_json}. Download MAD_full_dataset.json per README.md "
            "or pass --stage figures to render figures from precomputed artifacts."
        )
    with open(raw_json, "r", encoding="utf-8") as f:
        return json.load(f)


def run_extract_stage(raw_json: Path, features_csv: Path) -> "pd.DataFrame":
    """Extract 12 dual-graph metrics and temporal drift features into a CSV table."""
    from mast_graph.metrics import extract_corpus_features

    print(f"[extract] Loading raw dataset from {raw_json}...")
    raw_data = _load_raw_dataset(raw_json)
    df = extract_corpus_features(raw_data, normalize_broadcast=True)
    features_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(features_csv, index=False)
    print(f"[extract] Saved {len(df)} traces x {len(df.columns)} columns to {features_csv}")
    return df


def run_stats_stage(
    raw_json: Path,
    features_csv: Path,
    results_json: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run RQ1, RQ2 GLMM, RQ3 CV/LOFOG, ablations, and counterfactual interventions."""
    import pandas as pd
    from mast_graph.evaluation import (
        build_feature_tiers,
        compute_lofog_error_breakdown,
        compute_n30_confidence_intervals,
        evaluate_broadcast_ablation,
        evaluate_cv_tier,
        evaluate_feature_importance,
        evaluate_few_shot_calibration,
        evaluate_framework_feature_ablation,
        evaluate_lofog,
        evaluate_matched_subset,
        paired_bootstrap_test,
    )
    from mast_graph.intervention import evaluate_counterfactual_interventions
    from mast_graph.stats_glmm import run_rq1_analysis, run_rq2_analysis

    print(f"[stats] Loading features from {features_csv} and raw traces from {raw_json}...")
    df = pd.read_csv(features_csv)
    raw_data = _load_raw_dataset(raw_json)
    raw_texts = [raw_data[int(r["row_idx"])]["trace"]["trajectory"] for _, r in df.iterrows()]

    y_cats = df[["success", "cat_1", "cat_2", "cat_3"]].values
    y_modes = df[[f"mode_{m}" for m in MODES_14]].values
    y_strat = df["macro_class"].values
    mas_names = df["mas_name"].values

    # Deduplicated corpus (N = 1,537 unique non-empty trajectories) for all primary stats & CV
    df_dedup = df[df["is_unique_nonempty"] == 1].copy().reset_index(drop=True)
    raw_texts_dedup = [raw_data[int(r["row_idx"])]["trace"]["trajectory"] or "" for _, r in df_dedup.iterrows()]
    y_cats_d = df_dedup[["success", "cat_1", "cat_2", "cat_3"]].values
    y_modes_d = df_dedup[[f"mode_{m}" for m in MODES_14]].values
    y_strat_d = df_dedup["macro_class"].values
    mas_names_d = df_dedup["mas_name"].values

    print(f"[stats] Running RQ1 binary Mann-Whitney U tests on deduplicated N={len(df_dedup)} traces...")
    rq1_dedup = run_rq1_analysis(df_dedup)

    print(f"[stats] Fitting RQ2 Binomial GLMMs on deduplicated N={len(df_dedup)} (+ matched N=851)...")
    rq2_dedup, rq2_matched = run_rq2_analysis(df_dedup, matched_size=851, random_state=seed)

    print(f"[stats] Running full-corpus N={len(df)} sensitivity checks for RQ1 & RQ2...")
    rq1_full = run_rq1_analysis(df)
    rq2_full, _ = run_rq2_analysis(df, matched_size=851, random_state=seed)

    print(f"[stats] Building feature tiers on deduplicated N={len(df_dedup)} traces (5-fold CV + LOFOG)...")
    tiers = build_feature_tiers(df_dedup, raw_texts_dedup, random_state=seed, include_matched_rf=True)
    rq3_results: Dict[str, Any] = {}
    oof_cats: Dict[str, np.ndarray] = {}

    for tname, x_mat in tiers.items():
        cv_res = evaluate_cv_tier(
            x_mat,
            y_cats_d,
            y_modes_d,
            y_strat_d,
            tname,
            n_splits=5,
            random_state=seed,
            raw_texts=raw_texts_dedup,
        )
        oof_cats[tname] = cv_res.pop("_oof_pred_cats")
        cv_res.pop("_oof_pred_modes", None)
        lofog_res = evaluate_lofog(x_mat, mas_names_d, y_cats_d, y_modes_d, tname)
        rq3_results[tname] = {**cv_res, **lofog_res}
        print(
            f"  Tier {tname:12s} (N={len(df_dedup)}): Cat F1={cv_res['cat_f1_mean']:.3f}, "
            f"Mode14 F1={cv_res['mode14_f1_mean']:.3f}, "
            f"LOFOG Cat F1={lofog_res['lofog_cat_f1_mean']:.3f}"
        )

    rq3_results["paired_tests"] = {
        "B1_to_M1": paired_bootstrap_test(y_cats_d, oof_cats["B1"], oof_cats["M1"], random_state=seed),
        "M1_to_M2": paired_bootstrap_test(y_cats_d, oof_cats["M1"], oof_cats["M2"], random_state=seed),
        "M2_to_M3": paired_bootstrap_test(y_cats_d, oof_cats["M2"], oof_cats["M3"], random_state=seed),
        "B2_to_M3": paired_bootstrap_test(y_cats_d, oof_cats["B2"], oof_cats["M3"], random_state=seed),
        "M3_to_M3_plus_text": paired_bootstrap_test(
            y_cats_d, oof_cats["M3"], oof_cats["M3_plus_text"], random_state=seed
        ),
        "B1_2_RF_to_M2": paired_bootstrap_test(y_cats_d, oof_cats["B1_2_RF"], oof_cats["M2"], random_state=seed),
        "B1_4_RF_to_M2": paired_bootstrap_test(y_cats_d, oof_cats["B1_4_RF"], oof_cats["M2"], random_state=seed),
        "B2_to_M2": paired_bootstrap_test(y_cats_d, oof_cats["B2"], oof_cats["M2"], random_state=seed),
        "B2_RF_to_M2": paired_bootstrap_test(y_cats_d, oof_cats["B2_RF"], oof_cats["M2"], random_state=seed),
        "B1_4_RF_to_M3_graph_vol": paired_bootstrap_test(
            y_cats_d, oof_cats["B1_4_RF"], oof_cats["M3_graph_vol"], random_state=seed
        ),
        "B1_4_RF_to_M3": paired_bootstrap_test(y_cats_d, oof_cats["B1_4_RF"], oof_cats["M3"], random_state=seed),
        "B1_6_RF_to_M3": paired_bootstrap_test(y_cats_d, oof_cats["B1_6_RF"], oof_cats["M3"], random_state=seed),
        "B2_RF_to_M3": paired_bootstrap_test(y_cats_d, oof_cats["B2_RF"], oof_cats["M3"], random_state=seed),
    }

    # Sensitivity check: StratifiedGroupKFold grouped by trajectory hash on all N = 1,638 rows
    if "traj_hash" in df.columns:
        traj_groups = df["traj_hash"].values
    else:
        import hashlib

        traj_groups = np.array([
            hashlib.md5((t or "").strip().encode("utf-8", errors="ignore")).hexdigest()
            for t in raw_texts
        ])
    print(f"[stats] Running StratifiedGroupKFold sensitivity check on N={len(df)} (grouped by traj_hash)...")
    tiers_full = build_feature_tiers(df, raw_texts, random_state=seed, include_text=False)
    rq3_grouped: Dict[str, Any] = {}
    for tname in ("B0", "B1", "B2", "M1", "M2", "M3", "M3_plus_text"):
        x_mat = tiers_full["M3"] if tname == "M3_plus_text" else (tiers_full["B1"] if tname == "B2" else tiers_full[tname])
        g_res = evaluate_cv_tier(
            x_mat,
            y_cats,
            y_modes,
            y_strat,
            tname,
            n_splits=5,
            random_state=seed,
            groups=traj_groups,
            raw_texts=raw_texts,
        )
        g_res.pop("_oof_pred_cats", None)
        g_res.pop("_oof_pred_modes", None)
        rq3_grouped[tname] = g_res

    print(f"[stats] Computing RF Gini MDI and out-of-fold Permutation Importance on N={len(df_dedup)}...")
    imp_gini, imp_perm = evaluate_feature_importance(df_dedup, y_cats_d, y_strat_d)
    rq3_results["feature_importance_12"] = imp_gini
    rq3_results["permutation_importance_12"] = imp_perm

    print("[stats] Running LOFOG confusion breakdown, few-shot calibration, and n=30 CIs...")
    lofog_err = compute_lofog_error_breakdown(tiers["M3"], mas_names_d, y_modes_d)
    few_shot_cal = evaluate_few_shot_calibration(tiers["M3"], mas_names_d, y_cats_d, y_modes_d)
    n30_ci = compute_n30_confidence_intervals(df_dedup, tiers["M3"], y_cats_d)

    print("[stats] Running exact N=851 matched benchmark, broadcast ablation, and framework-feature ablation...")
    matched_851 = evaluate_matched_subset(df, raw_data, matched_size=851, random_state=seed)
    bcast_ablation = evaluate_broadcast_ablation(df_dedup, raw_data, tiers["M1"], y_cats_d, y_modes_d, y_strat_d)
    fw_ablation = evaluate_framework_feature_ablation(df_dedup, tiers, y_cats_d, y_modes_d, y_strat_d, random_state=seed)

    print("[stats] Evaluating Section VI structural triggers & counterfactual interventions...")
    sec6_intervention = evaluate_counterfactual_interventions(df, raw_data, tiers_full["M3"])

    fw_counts = df["mas_name"].value_counts().to_dict()
    fw_counts_dedup = df_dedup["mas_name"].value_counts().to_dict()
    output: Dict[str, Any] = {
        "metadata": {
            "n_total": int(len(df)),
            "n_unique_nonempty": int(len(df_dedup)),
            "rq1_method": "binary_mann_whitney_u_per_category_vs_success",
            "rq1_eval_scope": "deduplicated_unique_nonempty_N1537",
            "rq2_eval_scope": "deduplicated_unique_nonempty_N1537",
            "rq3_eval_scope": "deduplicated_unique_nonempty_N1537",
            "frameworks": {str(k): int(v) for k, v in fw_counts.items()},
            "frameworks_dedup": {str(k): int(v) for k, v in fw_counts_dedup.items()},
            "success_n": int(df["success"].sum()),
            "any_failure_n": int(df["any_failure"].sum()),
            "cat_counts": {c: int(df[c].sum()) for c in ("cat_1", "cat_2", "cat_3")},
            "mode_counts": {m: int(df[f"mode_{m}"].sum()) for m in MODES_14},
            "dedup_success_n": int(df_dedup["success"].sum()),
            "dedup_any_failure_n": int(df_dedup["any_failure"].sum()),
            "dedup_cat_counts": {c: int(df_dedup[c].sum()) for c in ("cat_1", "cat_2", "cat_3")},
            "feature_importance_method": "Random Forest Mean Decrease in Impurity (Gini Importance, n_jobs=1)",
        },
        "rq1": rq1_dedup,
        "rq1_dedup_1537": rq1_dedup,
        "rq1_full_1638": rq1_full,
        "rq2": rq2_dedup,
        "rq2_dedup_1537": rq2_dedup,
        "rq2_full_1638": rq2_full,
        "rq2_matched_851": rq2_matched,
        "rq3": rq3_results,
        "rq3_grouped_1638": rq3_grouped,
        "matched_851": matched_851,
        "broadcast_ablation": bcast_ablation,
        "framework_feature_ablation": fw_ablation,
        "lofog_error_breakdown": lofog_err,
        "lofog_few_shot_calibration": few_shot_cal,
        "lofog_n30_ci": n30_ci,
        "section6_intervention": sec6_intervention,
    }

    results_json.parent.mkdir(parents=True, exist_ok=True)
    with open(results_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"[stats] Saved empirical results JSON to {results_json}")
    return output


def run_figures_stage(features_csv: Path, results_json: Path, figures_dir: Path) -> None:
    """Generate all six 300-DPI figures from empirical outputs."""
    print(f"[figures] Generating 300-DPI figures in {figures_dir}...")
    generate_all_figures(features_csv=features_csv, results_json=results_json, figures_dir=figures_dir)
    print(f"[figures] Completed generating figures in {figures_dir}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MAST-Graph: Topology-first diagnostic pipeline for multi-agent failure detection."
    )
    parser.add_argument(
        "--stage",
        choices=("all", "extract", "stats", "figures"),
        default="all",
        help="Pipeline stage to execute (default: all).",
    )
    parser.add_argument(
        "--raw-json",
        type=Path,
        default=REPO_ROOT / "data" / "MAD_full_dataset.json",
        help="Path to raw MAD_full_dataset.json trace corpus.",
    )
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=REPO_ROOT / "data" / "mast_graph_features.csv",
        help="Path to extracted dual-graph features CSV.",
    )
    parser.add_argument(
        "--results-json",
        type=Path,
        default=REPO_ROOT / "data" / "mast_graph_empirical_results.json",
        help="Path to empirical statistical/benchmark results JSON.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=REPO_ROOT / "figures",
        help="Output directory for 300-DPI PNG figures.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic splits and ensembles (default: 42).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage in ("all", "extract"):
        run_extract_stage(args.raw_json, args.features_csv)
    if args.stage in ("all", "stats"):
        run_stats_stage(args.raw_json, args.features_csv, args.results_json, seed=args.seed)
    if args.stage in ("all", "figures"):
        run_figures_stage(args.features_csv, args.results_json, args.figures_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
