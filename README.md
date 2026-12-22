# MAST-Graph

[![DOI](https://zenodo.org/badge/github/1483322272.svg)](https://doi.org/10.5281/zenodo.25448592)

Graph-structural analysis, early failure forecasting, and lightweight runtime guardrail code for Multi-Agent LLM System (MAS) failure modes.

This repository contains **all code, derived feature/result artifacts, figure generators, unit tests, LaTeX manuscript sources, and live guardrail evaluation logs** used in the paper *"MAST-Graph: Graph-Structural Analysis of Multi-Agent LLM Failure Modes"*.

---

## Repository Layout & Transparency Map

| Component | Path | Purpose |
|---|---|---|
| Core package | [`mast_graph/`](mast_graph/) | Framework-specific trace parsers (`parsers.py`), 12 size-normalized dual-graph metrics (`metrics.py`), RQ1/RQ2 GLMMs (`stats_glmm.py`), CV/LOFOG/ablation evaluation (`evaluation.py`), offline counterfactual feature-sensitivity checks (`intervention.py`), Figures 1/3/4/5/6 rendering (`plotting.py`), and online guardrail (`guardrail.py`). |
| Unified pipeline | [`run_pipeline.py`](run_pipeline.py) | CLI entrypoint for `extract`, `stats`, and `figures` stages (`--stage all --seed 42`). |
| Experiment & figure scripts | [`scripts/`](scripts/) | Extended experiments (`run_novelty_extensions.py`), optional supplementary external/guardrail scripts (`run_tier2_external_validation.py`, `run_live_guardrail_eval.py`), and figure generation (`generate_figures_*.py`). See [`scripts/README.md`](scripts/README.md). |
| Precomputed outputs & external data | [`data/`](data/) | Extracted features (`mast_graph_features.csv`), empirical results (`mast_graph_empirical_results.json`), prefix/cascade/baseline JSON (`mast_graph_novelty_results.json`), and optional supplementary benchmark artifacts (`mast_graph_tier2_external_results.json`, `HumanEval.jsonl`, `MAD_human_labelled_dataset.json`, `external/who_and_when/*.parquet`). See [`data/README.md`](data/README.md). |
| Supplementary guardrail logs | [`results/`](results/) | Exact JSON summaries and JSONL turn-by-turn traces for the optional runtime-guardrail dormancy audit (`dormancy_30/`) and stress tests (`stress_5_fresh/`, `stress_hard5/`). See [`results/README.md`](results/README.md). |
| Publication figures | [`figures/`](figures/) | 300-DPI PNG figures (`Figure1_Pipeline.png` through `Figure8_Triage_And_External.png`), `Figure1_Pipeline.{svg,pdf}`, and the 16 figure and subfigure panels in [`figures/peerj_figures/`](figures/peerj_figures/) used by the LaTeX manuscript. |
| Manuscript sources | [`LaTeX/`](LaTeX/) | PeerJ Computer Science LaTeX source ([`peerj_main.tex`](LaTeX/peerj_main.tex), [`references.bib`](LaTeX/references.bib)). |
| Unit tests | [`tests/`](tests/) | 31 offline unit tests covering parsers, broadcast normalization, RQ1/RQ2 stats, grouped CV, fold-local TF-IDF/SVD, offline interventions, and runtime guardrail triggers/AG2 hooks. |

---

## Setup

```bash
pip install -r requirements.txt
```

### Upstream Dataset (`MAD_full_dataset.json`)

The raw 199.6 MB `data/MAD_full_dataset.json` corpus from [`mcemri/MAST-Data`](https://huggingface.co/datasets/mcemri/MAST-Data) (CC-BY-4.0) exceeds GitHub's 100 MB file size limit and is listed in `.gitignore`.
- To re-run `--stage extract`, `--stage stats`, `scripts/run_novelty_extensions.py`, or `scripts/generate_figures_2_7_8.py` from raw transcripts, download `MAD_full_dataset.json` from Hugging Face into `data/MAD_full_dataset.json`.
- All derived feature matrices, statistical JSON outputs, external benchmark files, and pre-rendered figures are committed in `data/` and `figures/`, so figure rendering (`--stage figures`) and unit tests (`tests/`) work out of the box without downloading `MAD_full_dataset.json`.

---

## Reproducing All Experiments

### 1. Unit Tests (Offline, 31 Tests)
```bash
python -m unittest discover -s tests -v
```

### 2. Core Empirical Pipeline (RQ1, RQ2 GLMM, RQ3 CV/LOFOG, Ablations, Offline Feature-Sensitivity)
```bash
python run_pipeline.py --stage all --seed 42
```
Individual stages:
- `python run_pipeline.py --stage extract` -> `data/mast_graph_features.csv` (`1,638` annotated traces across 7 frameworks; `1,537` deduplicated unique non-empty traces).
- `python run_pipeline.py --stage stats` -> `data/mast_graph_empirical_results.json`.
- `python run_pipeline.py --stage figures` -> `Figure1_Pipeline.{png,svg,pdf}`, `Figure3_TemporalTertiles.png`, `Figure4_RQ1_Distributions.png`, `Figure5_RQ2_GLMM.png`, `Figure6_RQ3_Benchmarks.png` in `figures/`.

*(Backward-compatible wrappers `scripts/compute_mast_graph_all.py`, `scripts/run_rq1_rq2_rq3_stats.py`, `scripts/generate_highres_figures.py`, and `scripts/generate_figures_1_3_4_5_6.py` delegate directly to `run_pipeline.py`.)*

### 3. Prefix Forecasting, Multi-Category Cascades, and Learned Graph/Text Baselines
```bash
python scripts/run_novelty_extensions.py
```
Outputs `data/mast_graph_novelty_results.json` (requires `torch` and `data/MAD_full_dataset.json`).

### 4. Supplementary External Benchmark Scripts (`Who&When` + `MAD_human_labelled_dataset.json`, Optional)
```bash
python scripts/run_tier2_external_validation.py
```
Outputs `data/mast_graph_tier2_external_results.json` using `data/external/who_and_when/*.parquet` and `data/MAD_human_labelled_dataset.json` (requires `pyarrow` and `data/mast_graph_features.csv`).

### 5. Figures 2, 7, and 8
```bash
python scripts/generate_figures_2_7_8.py
```
Generates `figures/Figure2_Topologies.png` (empirical $G_{AT}$ case topologies; requires `data/MAD_full_dataset.json`) along with supplementary `figures/Figure7_Anytime_Cascades.png` and `figures/Figure8_Triage_And_External.png`.

### 6. Optional Live Guardrail Evaluation (API Key Required)
Supplementary script running Baseline vs. MAST-Graph Runtime Guardrail (`t >= 4` triggers for `R_dyad > 0.70`, `rho_adj < -0.25`, `V_sink_late < 0.15`, cooldown 3 turns) on auto-graded HumanEval or GSM8K tasks:

```powershell
# Offline plumbing check (no API calls):
python scripts/run_live_guardrail_eval.py --dry-run --num-tasks 2

# Live dormancy & specificity audit (results/dormancy_30/):
$env:GEMINI_API_KEY = "YOUR_API_KEY"
python scripts/run_live_guardrail_eval.py --engine rest --provider gemini --model gemini-2.5-flash --task humaneval --num-tasks 30 --temperature 0.0 --max-turns 16 --output-dir results/dormancy_30 --resume

# Live loosened-threshold stress test (results/stress_5_fresh/ and results/stress_hard5/):
python scripts/run_live_guardrail_eval.py --engine rest --provider gemini --model gemini-2.5-flash --task humaneval --task-ids 42 61 104 105 145 --temperature 0.0 --max-turns 16 --min-turn 2 --r-dyad-threshold 0.30 --output-dir results/stress_5_fresh
python scripts/run_live_guardrail_eval.py --engine rest --provider gemini --model gemini-2.5-flash --task humaneval --task-ids 109 123 124 130 132 --temperature 0.0 --max-turns 16 --min-turn 2 --r-dyad-threshold 0.30 --output-dir results/stress_hard5

# Native AG2 GroupChat hook alternative (`pip install ag2[openai]`):
python scripts/run_live_guardrail_eval.py --engine ag2 --provider gemini --model gemini-2.5-flash --task humaneval --num-tasks 30 --temperature 0.0 --max-turns 16 --resume
```

---

## Methodological & Implementation Transparency Notes

1. **Corpus Deduplication & Sensitivity Checks:** Of 1,642 traces in `MAD_full_dataset.json`, 1,638 carry complete MAST annotations, which deduplicate to **$N = 1,537$** unique non-empty trajectories. All primary RQ1, RQ2, RQ3, and Tier 1 analyses operate on `N = 1,537`; `run_pipeline.py` also records full-corpus (`N = 1,638`) sensitivity checks via `StratifiedGroupKFold` grouped by `traj_hash`.
2. **Leakage-Free Text Baselines:** Both `B2` (TF-IDF + SVD-50 in `mast_graph/evaluation.py`) and `B3` (Multi-scale Word 1–2 gram + Char-wb 3–5 gram SVD-128 + 2-layer PyTorch `NeuralTextMLP` in `scripts/run_novelty_extensions.py`) fit vectorizers and SVD strictly inside each training fold. Note that `B3` is an offline-safe multi-scale n-gram neural MLP (not a pretrained transformer).
3. **Fine-Grained 14-Mode vs. Macro-Category Trade-off:** Combined topology+volume (`M3`) outperforms text baselines on 4-class macro-category prediction (0.769 vs. 0.734–0.748 Cat Macro-F1), while matching Random Forest over the six volume/length features alone (0.767, $p = 0.520$). Conversely, text baselines (0.489–0.510) and six-feature volume/length (0.471) outperform `M3` (0.459) on the 14 fine-grained failure modes, and zero-shot cross-framework transfer (`LOFOG` 0.542 Cat F1 vs. 0.559 dual-graph RF / 0.593 linear agent volume) requires few-shot calibration.
4. **Offline Feature-Sensitivity vs. Live Guardrail Evidence Scopes:**
   - `mast_graph/intervention.py` evaluates counterfactual feature edits on `N = 263` flagged failing traces scored by the same `M3` classifier—this is an **offline feature-sensitivity check**, not causal or closed-loop recovery evidence.
   - `results/dormancy_30/` (`evidence_1_live_dormancy_audit`) measures trigger dormancy (29/30 dormant), specificity (1 trigger on `HumanEval/132`), and CPU check latency (1.239 ms/check); non-triggered pass differences (28/29 vs. 27/29) reflect API sampling noise.
   - `results/stress_5_fresh/` and `results/stress_hard5/` (`evidence_2_live_stress_test`) use loosened thresholds (`t >= 2`, `R_dyad > 0.30`) to verify bounded rerouting mechanics without runaway turn cascades (5/5 vs. 5/5 and 4/5 vs. 4/5), not live task-recovery efficacy.
5. **Manuscript Files:** [`LaTeX/peerj_main.tex`](LaTeX/peerj_main.tex) (with [`LaTeX/references.bib`](LaTeX/references.bib) and [`figures/peerj_figures/`](figures/peerj_figures/)) contains the PeerJ Computer Science LaTeX manuscript and bibliography.
6. **Secrets:** Local API keys stored in `.env` are excluded via `.gitignore` and never committed.
