# MAST-Graph Scripts Inventory

This directory contains all experiment runners, figure generators, and backward-compatible CLI wrappers used in the MAST-Graph project.

---

## 1. Core Pipeline Wrappers (Delegate to `../run_pipeline.py`)

| Script | Stage | Output |
|---|---|---|
| `compute_mast_graph_all.py` | `extract` | `../data/mast_graph_features.csv` (1,638 traces, 1,537 unique non-empty) |
| `run_rq1_rq2_rq3_stats.py` | `stats` | `../data/mast_graph_empirical_results.json` (RQ1, RQ2 GLMM, RQ3 CV/LOFOG, ablations, offline feature-sensitivity) |
| `generate_highres_figures.py` | `figures` | `../figures/Figure{1,3,4,5,6}_*.png` + `Figure1_Pipeline.{svg,pdf}` |
| `generate_figures_1_3_4_5_6.py` | `figures` | Alias wrapper delegating to `run_pipeline.py --stage figures` |

---

## 2. Extended Empirical & External Validation Scripts

| Script | Description | Inputs | Outputs |
|---|---|---|---|
| `run_novelty_extensions.py` | Tier 1 offline experiments: (1) Early-prefix anytime failure forecasting (`25%`, `33%`, `50%`, `75%`, `100%`) and disjoint temporal tertiles; (2) Multi-category cascade amplification GLMM & CV; (3) Baselines `G1` (spectral + directed motifs), `G2` (2-layer PyTorch GIN), `B3` (fold-local multi-scale word+char SVD-128 + `NeuralTextMLP`), `M3 + MultiScaleText`, and confidence-routed hybrid triage Pareto curve. | `../data/mast_graph_features.csv`, `../data/MAD_full_dataset.json` | `../data/mast_graph_novelty_results.json` |
| `run_tier2_external_validation.py` | Optional supplementary zero-shot validation on `Who&When` (`126` Algorithm-Generated + `58` Hand-Crafted failure traces: failure recall, culprit agent "Who" ranking, mistake-step "When" correlation) and `MAD_human_labelled_dataset.json` (`19` consensus traces). | `../data/mast_graph_features.csv`, `../data/external/who_and_when/*.parquet`, `../data/MAD_human_labelled_dataset.json` | `../data/mast_graph_tier2_external_results.json` |
| `run_live_guardrail_eval.py` | Optional supplementary live Baseline vs. MAST-Graph Runtime Guardrail evaluator (`--engine rest` for Gemini/OpenAI HTTP, `--engine ag2` for native AG2 `GroupChat`, or `--dry-run` offline smoke check). Enforces `t >= 4` triggers (`R_dyad > 0.70`, `rho_adj < -0.25`, `V_sink_late < 0.15`) and logs stratified noise-floor vs. triggered results with explicit evidence scope tags. | `../data/benchmarks/HumanEval.jsonl` (or GSM8K cache) + `GEMINI_API_KEY` / `OPENAI_API_KEY` | `../results/<run>/live_guardrail_traces.jsonl`, `live_guardrail_summary.json` |

---

## 3. Publication Figure Scripts

| Script | Description | Outputs |
|---|---|---|
| `generate_figures_2_7_8.py` | Renders empirical $G_{AT}$ topologies (`Figure2_Topologies.png`, requires `MAD_full_dataset.json`), anytime prefix & cascade plots (`Figure7_Anytime_Cascades.png`), and hybrid triage + external validation plots (`Figure8_Triage_And_External.png`). | `../figures/Figure2_Topologies.png`, `Figure7_Anytime_Cascades.png`, `Figure8_Triage_And_External.png` |
| `generate_novelty_figures.py` | Backward-compatible wrapper delegating to `generate_figures_2_7_8.py`. | Same as above |
