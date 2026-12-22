---
license: cc-by-4.0
tags:
- code
- agents
- multi-agent-systems
- mast
- mad
- llm
pretty_name: 'MAD: Multi-Agent System Traces Dataset'
configs:
- config_name: default
  data_files:
  - split: train
    path: MAD_full_dataset.json
- config_name: human_labelled
  data_files:
  - split: train
    path: MAD_human_labelled_dataset.json
---

# Data Directory

## 1. Upstream Corpus: `MAD: Multi-Agent System Traces Dataset` (`mcemri/MAST-Data`)

Execution traces from multi-agent systems (MAS), annotated with the Multi-Agent Systems
Failure Taxonomy (MAST). Each record gives the MAS, the LLM behind it, the benchmark task,
the full trace, and binary annotations for the 14 MAST failure modes.

Code: https://github.com/multi-agent-systems-failure-taxonomy/MAST

1642 traces · 7 MAS frameworks · 8 benchmarks · 5 LLMs.

### Upstream Files

| file | rows | status in git | notes |
|---|---|---|---|
| `MAD_full_dataset.json` | 1642 (1638 annotated; 1537 unique non-empty) | **Gitignored (199.6 MB > 100 MB GitHub limit)** | Download from Hugging Face `mcemri/MAST-Data` into `data/MAD_full_dataset.json` to re-run extraction from raw logs. |
| `MAD_human_labelled_dataset.json` | 19 | Tracked | Inter-annotator agreement study, 3 human annotators. |

### Schema

| field | type | |
|---|---|---|
| `mas_name` | string | AG2, MetaGPT, ChatDev, Magentic, AppWorld, HyperAgent, OpenManus |
| `llm_name` | string | GPT-4o, Claude, GPT-4o-mini, Qwen, CodeLlama |
| `benchmark_name` | string | ProgramDev, ProgramDev-v2, GSM, Olympiad, GAIA, MMLU, Test-C, SWE-Bench-Lite |
| `trace_id` | int | index within its config |
| `trace` | dict | `{key, index, trajectory}` |
| `mast_annotation` | dict | 14 codes → `1`, `0`, or `null` where the annotation is unavailable |

### Taxonomy

**Specification** — `1.1` Disobey Task Specification · `1.2` Disobey Role Specification ·
`1.3` Step Repetition · `1.4` Loss of Conversation History · `1.5` Unaware of Termination Conditions

**Inter-Agent Misalignment** — `2.1` Conversation Reset · `2.2` Fail to Ask for Clarification ·
`2.3` Task Derailment · `2.4` Information Withholding · `2.5` Ignored Other Agent's Input ·
`2.6` Reasoning-Action Mismatch

**Task Verification** — `3.1` Premature Termination · `3.2` No or Incomplete Verification ·
`3.3` Incorrect Verification

### Upstream Notes

- In `MAD_full_dataset.json`, annotations are produced by an LLM judge, not by human labelling.
- In `MAD_human_labelled_dataset.json`, each round uses a different revision of the taxonomy (18, 17, 17 and 14 modes) and the codes are not comparable across rounds.

### Upstream Citation

```bibtex
@inproceedings{cemri2025mast,
  title     = {Why Do Multi-Agent LLM Systems Fail?},
  author    = {Cemri, Mert and Pan, Melissa Z. and Yang, Shuyi and Agrawal, Lakshya A. and Chopra, Bhavya and Tiwari, Rishabh and Keutzer, Kurt and Parameswaran, Aditya and Klein, Dan and Ramchandran, Kannan and Zaharia, Matei and Gonzalez, Joseph E. and Stoica, Ion},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2025}
}
```

---

## 2. Derived Outputs & External Validation Datasets (Tracked in Git)

| Path | Generator / Source | Description |
|---|---|---|
| `mast_graph_features.csv` | `run_pipeline.py --stage extract` | 1,638 annotated trace rows × extracted $G_A$, $G_{AT}$, and temporal delta metrics, plus `traj_hash` and `is_unique_nonempty` (`1,537` unique non-empty traces). |
| `mast_graph_empirical_results.json` | `run_pipeline.py --stage stats` | RQ1 binary Mann-Whitney U + BH-FDR results, RQ2 Binomial GLMMs (dedup `N=1,537`, matched `N=851`, full `N=1,638`, plus nested `R2_m_topo`/`R2_m_vol`), RQ3 5-fold CV (including matched-RF tiers) & LOFOG benchmarks, `StratifiedGroupKFold` (`N=1,638`), ablations, few-shot calibration, and supplementary offline feature-sensitivity check. |
| `mast_graph_novelty_results.json` | `scripts/run_novelty_extensions.py` | Tier 1 extensions on `N=1,537`: anytime prefix forecasting (`25%–100%`), disjoint tertile divergence, multi-category cascade GLMM/CV, `G1` spectral/motifs, `G2` 2-layer PyTorch GIN, `B3` multi-scale word+char `NeuralTextMLP`, and confidence-routed hybrid triage Pareto curves. |
| `mast_graph_tier2_external_results.json` | `scripts/run_tier2_external_validation.py` | Tier 2 zero-shot evaluation on `Who&When` (`N=184`) and `MAD_human_labelled_dataset.json` (`N=19`). |
| `benchmarks/HumanEval.jsonl` | Cached from `openai/human-eval` | 164 HumanEval coding tasks used by `scripts/run_live_guardrail_eval.py`. |
| `external/who_and_when/*.parquet` | `Kevin355/Who_and_When` | `Algorithm-Generated.parquet` (126 traces) and `Hand-Crafted.parquet` (58 traces) used for zero-shot external validation. |
