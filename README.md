# Replication Package: On the Effectiveness of Retrieval-Augmented Self-Admitted Technical Debt Repayment

**Authors:** Yizheng He, Longlong Yu, Jidong Ge (Nanjing University), and Liguo Huang (Southern Methodist University)  
**Affiliations:** State Key Laboratory for Novel Software Technology, Nanjing University, China; Department of Computer Science, Southern Methodist University, Dallas, TX, USA

This repository provides the code, prompts, experiment configurations, trained candidate rankers, split manifests, human-evaluation records, and aggregated result tables needed to reproduce the empirical findings, tables, and figures of *On the Effectiveness of Retrieval-Augmented Self-Admitted Technical Debt Repayment*.

---

## Repository Layout

```text
satd-repayment-replication/
├── README.md                        # Overview, setup, and mapping to paper tables/figures
├── DATA_DICTIONARY.md               # Column schemas for all CSVs and saved models
├── LICENSE                          # MIT license
├── requirements.txt                 # Minimal Python dependencies
├── configs/
│   └── experiment_manifest.yaml     # Model, decoding, retrieval, ranker, and bootstrap settings
├── prompts/
│   ├── shared_history_wrapper.txt   # Cross-repository historical case prompt block (k <= 3)
│   ├── noexplain.txt                # Direct NoExplain prompt template
│   ├── cot.txt                      # Standard chain-of-thought (CoT) prompt template
│   ├── evidence_bound.txt           # Four-clause evidence-bound (EB) planning prompt
│   └── scot_control.txt             # SCoT-style control-flow prompt control (§6.3)
├── src/
│   ├── retrieval.py                 # Views, BM25Okapi, RRF hybrid fusion, and ExactMatchGate
│   ├── features.py                  # Step 1 Python validity, Step 2 non-comment filter, 33f/30f features
│   ├── java_frontend.py             # Step 1 javac parse-only frontend wrapper
│   ├── selector.py                  # Consensus, Filt+Consensus, Ranker-only, and Learned selectors
│   ├── metrics_and_stats.py         # Repository-clustered paired bootstrap & Holm-Bonferroni tests
│   ├── java/                        # Java parse-only validator & recovery probe sources
│   └── official_eval/SATD_tool.py   # Upstream evaluation script (Sheikhaei et al., TOSEM 2026)
├── models/                          # 16 trained pointwise rankers ({4 LLMs} x {Py, Ja} x {33f, 30f})
├── data/
│   ├── README.md                    # Instructions to obtain the upstream benchmark dataset
│   └── split_manifests/             # Exact test IDs, difficulty labels, and exact-match flags (14,758 targets)
├── results/                         # 13 result CSVs and 2,988 paired bootstrap tests
├── human_eval/                      # Annotation guidelines, 256 rater records, 128 adjudicated pairs, 49 Stage-2 verdicts
└── analysis/
    ├── verify_all.py                # Offline checks for results, models, pipeline, tables, and figures
    ├── reproduce_tables.py          # Reproduces all 12 empirical tables (Tables 1, 3-5, 7-14)
    └── reproduce_figures.py         # Reproduces all 3 empirical figures (Figures 2, 3, 5) from CSVs
```

---

## Quick Start

All verification, table rendering, and figure generation scripts run on CPU without a GPU or API keys:

```bash
pip install -r requirements.txt

# 1. Verify result tables, human-evaluation stats, trained rankers, and src/ selectors
python analysis/verify_all.py

# 2. Reproduce all 12 empirical tables (printed to stdout; add --out-dir outputs/tables to save)
python analysis/reproduce_tables.py --out-dir outputs/tables

# 3. Regenerate all 3 empirical figures (PDF + PNG) from results/*.csv
python analysis/reproduce_figures.py --out-dir outputs/figures --formats pdf,png
```

To run Java Step 1 syntax validation in `src/java_frontend.py` on custom generations, ensure JDK 17+ (`javac` and `java`) is available on `PATH` or via `JAVA_HOME`.

---

## Mapping to Paper Tables and Figures

| Paper Artifact | Backing Data / Code | Reproduction Command / Location |
| :--- | :--- | :--- |
| **Table 1** (Dataset & strata) | `results/dataset_summary.csv`, `data/split_manifests/` | `python analysis/reproduce_tables.py --table 1` |
| **Table 2** (RQ1 strategies) | `configs/experiment_manifest.yaml`, `src/retrieval.py` | Specification table |
| **Tables 3–4** (RQ1 Python & Java) | `results/rq1_retrieval_192.csv` (incl. BLEU-diff & CrystalBLEU-diff) | `python analysis/reproduce_tables.py --table 3` / `4` |
| **Figure 2** (RQ1 mechanisms) | `results/rq1_mechanisms.csv` | `python analysis/reproduce_figures.py --figure 2` |
| **Table 5** (RQ2 prompt shifts) | `results/rq2_prompt_shifts_and_failures.csv` | `python analysis/reproduce_tables.py --table 5` |
| **Figure 3** (RQ2 failure profiles) | `results/rq2_prompt_shifts_and_failures.csv` | `python analysis/reproduce_figures.py --figure 3` |
| **Table 6** (33 selector features) | `src/features.py` (`FEATURE_NAMES_33`, `FEATURE_NAMES_30`) | Feature schema in `src/features.py` |
| **Table 7** (RQ3 overall effectiveness) | `results/rq3_rq4_workflow_ablation.csv`, `results/statistical_tests.csv` | `python analysis/reproduce_tables.py --table 7` |
| **Table 8a–b** (Human evaluation) | `human_eval/*.csv`, `human_eval/annotation_guidelines.md` | `python analysis/reproduce_tables.py --table 8` |
| **Table 9** (RQ4 2×2 ablation) | `results/rq3_rq4_workflow_ablation.csv` | `python analysis/reproduce_tables.py --table 9` |
| **§6.3 Edit calibration & split gains** | `results/rq4_edit_calibration.csv`, `results/rq4_ranker_split_gains.csv` | Verified in `analysis/verify_all.py` |
| **Table 10** (Selection step ablation) | `results/rq3_rq4_workflow_ablation.csv`, `results/statistical_tests.csv` | `python analysis/reproduce_tables.py --table 10` |
| **§6.3 SCoT control** | `prompts/scot_control.txt`, `results/rq4_scot_control.csv` | Verified in `analysis/verify_all.py` |
| **Tables 11–12** (RQ5 history sources) | `results/rq5_history_sources_and_robustness.csv`, `results/statistical_tests.csv` | `python analysis/reproduce_tables.py --table 11` / `12` |
| **Table 13** (Planning–retrieval interaction) | `results/rq5_planning_retrieval_interaction.csv` | `python analysis/reproduce_tables.py --table 13` |
| **Figure 5** (Recurrence-stratified retrieval gain) | `results/rq5_recurrence_strata.csv` | `python analysis/reproduce_figures.py --figure 5` |
| **Table 14** (Exact-match gating) | `results/rq5_exact_match_gating.csv` | `python analysis/reproduce_tables.py --table 14` |
| **§7.1–§7.2** (Observability & safety stats) | `human_eval/pairwise_adjudicated.csv` | Verified in `analysis/verify_all.py` |
| **§8 Shared-30f ranker robustness** | `results/rq5_history_sources_and_robustness.csv` (`Learned_30f`), `models/*_30f.joblib` | Verified in `analysis/verify_all.py` |

---

## External Datasets and Raw Model Outputs

- **Benchmark Dataset (`data/README.md`):** We adopt the repository-disjoint Python and Java SATD repayment dataset released by Sheikhaei et al. (ACM TOSEM 2026) unchanged. To respect upstream licensing and keep this repository lightweight, raw source-code tables are not redistributed here; `data/split_manifests/` provides exact target IDs, repositories, difficulty strata, and exact-match flags for all 14,758 test targets.
- **Archived Raw LLM Outputs (Zenodo):** Because raw generation outputs across 192 RQ1 configurations and multi-candidate RQ3–RQ5 pools exceed 1 GB compressed, per-target raw LLM outputs (together with an archival snapshot of this repository) are hosted on Zenodo at [https://doi.org/10.5281/zenodo.25729142](https://doi.org/10.5281/zenodo.25729142).

---

## Citation

```bibtex
@article{he2026satdrepayment,
  title   = {On the Effectiveness of Retrieval-Augmented Self-Admitted Technical Debt Repayment},
  author  = {He, Yizheng and Yu, Longlong and Ge, Jidong and Huang, Liguo},
  year    = {2026},
  note    = {Manuscript under review}
}
```
