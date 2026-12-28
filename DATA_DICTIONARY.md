# Data Dictionary

This document describes the schemas of all tabular files and serialized ranker models in this replication package. All CSV files are UTF-8 encoded and comma-delimited.

---

## 1. Quantitative Result Tables (`results/`)

### `results/dataset_summary.csv` (Table 1)
Repository-disjoint split counts and Test difficulty strata across Python and Java.
- `language`: Programming language (`Python`, `Java`).
- `train_targets`, `train_repos`: Target and distinct repository counts in Train.
- `dev_targets`, `dev_repos`: Target and distinct repository counts in Dev.
- `test_targets`, `test_repos`: Target and distinct repository counts in Test.
- `test_easy_targets`, `test_hard_targets`: Test partition by developer reference inserted lines (`Easy <= 2`, `Hard >= 3`).
- `total_targets`, `total_repos`: Totals across Train, Dev, and Test.

### `results/rq1_retrieval_192.csv` (Tables 3–4, Supplementary Secondary Metrics)
Full 192-configuration RQ1 benchmark across `All`, `Easy`, and `Hard` strata (576 rows = 192 × 3).
- `model`: `Gemma`, `Qwen`, `Mellum`, or `DeepSeek`.
- `language`: `Python` or `Java`.
- `prompt`: `NoExplain` or `CoT`.
- `strategy`: One of 12 case-selection strategies (`Zero-shot`, `Static`, `Random`, and `{BM25,Dense,Hybrid}/{comment,combined,code}`).
- `stratum`: `All`, `Easy`, or `Hard`.
- `n_targets`, `n_repos`: Evaluated test targets and repository clusters.
- `em_pct`: Exact Match percentage (0–100).
- `lemod_precision`, `lemod_recall`, `lemod_f1`: Mean per-target LEMOD precision, recall, and F1.
- `bleu_diff`, `crystalbleu_diff`: Mean per-target BLEU-diff and CrystalBLEU-diff.

### `results/rq1_mechanisms.csv` (Figure 2)
Per-target `BM25/comment − Zero-shot` LEMOD-F1 deltas under `CoT` across comment recurrence and developer edit archetypes (8 rows).
- `model`, `language`: Evaluation panel.
- `exact_non_stub_delta_f1`, `java_ide_stub_delta_f1`, `unseen_delta_f1`: Delta F1 by normalized comment recurrence (`NA` for Python IDE stubs, 0 targets).
- `pure_deletion_delta_f1`, `small_edit_delta_f1`, `pure_addition_delta_f1`, `large_rewrite_delta_f1`: Delta F1 by ground-truth developer edit archetype.

### `results/rq2_prompt_shifts_and_failures.csv` (Table 5, Figure 3, Finding 2)
Prompt shifts (`CoT − NoExplain`), greedy failure breakdown, and three-candidate recoverability under `BM25/comment` (8 rows).
- `delta_f1_cot_minus_noexplain`, `delta_precision_pp`, `delta_recall_pp`, `delta_em_pp`: Metric shifts from `NoExplain` to `CoT`.
- `delta_passive_zc_pp`, `delta_invalid_pp`: Shifts in valid zero-edit/comment-only rate and invalid output rate (percentage points).
- `em_gained_count`, `em_gained_from_zc_pct`: Targets gaining EM under `CoT` and share originating from `NoExplain` zero-edit/comment-only outputs.
- `em_lost_count`, `em_lost_mean_cot_f1`: Targets losing EM under `CoT` and their mean `CoT` LEMOD-F1.
- `cot_greedy_invalid_pct`, `cot_greedy_zero_edit_pct`, `cot_greedy_comment_only_pct`, `cot_greedy_cap_truncation_pct`: Greedy failure components under `BM25/comment + CoT`.
- `cot_greedy_valid_omission_proxy_pct`: Mutually exclusive valid omission-placeholder rate (excluding invalid and zero/comment-only outputs; Figure 3a).
- `cot_greedy_unmatched_del_atoms`, `cot_greedy_unmatched_ins_atoms`: Mean unmatched deleted and inserted token edit atoms per target (Figure 3b).
- `greedy_failure_count`, `three_candidate_recovery_pct`: Count of greedy invalid/zero-edit/comment-only failures and percentage recovered by a valid substantive candidate in the three-candidate pool.
- `cot_greedy_f1`, `cot_oracle_uv_f1`, `cot_oracle_headroom_f1`: Greedy F1, valid-pool oracle $U_v$ F1, and oracle headroom.

### `results/rq3_rq4_workflow_ablation.csv` (Tables 7, 9, 10, Supplementary Secondary Metrics)
Full RQ3 and RQ4 workflow and selector ablations across `All`, `Easy`, and `Hard` strata (312 rows).
- `history_source`: `BM25/comment` or `RQ1_Best (<strategy>)`.
- `prompt`: `CoT` or `EB`.
- `selector`: `Greedy`, `Consensus`, `Filt+Consensus`, `Ranker-only`, or `Learned`.
- `invalid_pct`: Invalid output percentage.
- `em_pct`, `lemod_precision`, `lemod_recall`, `lemod_f1`, `bleu_diff`, `crystalbleu_diff`: Automated evaluation metrics.

### `results/rq4_edit_calibration.csv` (§6.3 Edit Calibration & Plan Diagnostics)
Edit-volume calibration and plan diagnostics comparing `CoT + Learned` vs. `EB + Learned` under fixed `BM25/comment` (8 rows).
- `cot_mean_edit_atoms`, `eb_mean_edit_atoms`, `delta_edit_atoms`: Mean directed token edit atoms and shift.
- `cot_comment_only_pct`, `eb_comment_only_pct`, `delta_comment_only_pp`: Valid comment-only output rates and shift.
- `cot_invalid_pct`, `eb_invalid_pct`: Invalid output percentages.
- `eb_numbered_plan_pct`, `eb_explicit_case_rejection_pct`: Shares of EB plans following the numbered plan format and explicitly rejecting retrieved precedents in Part 2.
- `omission_phrase_*_pct`, `omission_proxy_*_pct`, `truncation_2048_*_pct`: Omission and output-cap truncation diagnostics (`NA` where not applicable).

### `results/rq4_ranker_split_gains.csv` (§6.3 Ranker Feature-Group Split Gains)
Normalized GBDT tree split-gain percentages across the four feature groups for the eight 33-feature rankers plus the eight-panel mean (9 rows).
- `edit_scope_alignment_pct`, `candidate_validity_structure_pct`, `target_grounding_pct`, `historical_alignment_pct`: Group split-gain percentages summing to 100%.

### `results/rq4_scot_control.csv` (§6.3 Prompt-Structure Control)
Qwen Python prompt-structure control comparing `CoT`, `SCoT`, and `EB` under learned selection across `All`, `Easy`, and `Hard` strata (9 rows).

### `results/rq5_history_sources_and_robustness.csv` (Tables 11–12, Shared-30f Robustness)
RQ5 history source comparisons (`None`, `Random`, `BM25`) across `Greedy`, `Consensus`, `Learned` (33f with history / 30f without history), and `Learned_30f` (shared 30-feature ranker robustness check) across `All`, `Easy`, and `Hard` strata (360 rows).
- Includes `input_tokens_delta_vs_cot_greedy_pct` and `total_tokens_delta_vs_cot_greedy_pct` token-cost deltas relative to single-call `BM25 + CoT + Greedy`.

### `results/rq5_planning_retrieval_interaction.csv` (Table 13, §6.4)
Factorial planning-by-retrieval interaction $I = \Delta_{\mathrm{EB}} - \Delta_{\mathrm{CoT}}$ ($\Delta = \mathrm{BM25} - \mathrm{None}$) across Tier 1 (`Greedy`, 8 panels) and Tier 2 (`Learned` and oracle $U_v$, 6 local panels; `NA` for hosted DeepSeek). Includes 95% repository-clustered bootstrap CIs and Holm-adjusted $p$-values.

### `results/rq5_recurrence_strata.csv` (Figure 5, §6.4)
Retrieval utility (`BM25/comment − None`) stratified by comment recurrence (`Exact_template`, `Java_IDE_stub`, `Unseen_debt`) with gate action (`retrieve` / `omit`), 95% CIs, Holm-adjusted $p$-values, and `CoT + Greedy` Java IDE stub reference deltas (20 rows).

### `results/rq5_exact_match_gating.csv` (Table 14, §6.4)
Exact-match gating accuracy, Holm-adjusted significance, and cost reductions across three stacks (`EB+Learned`, `EB+Consensus`, `CoT+Greedy`) and all eight panels (24 rows).
- `trigger_count`, `trigger_pct`: Verbatim normalized comment matches invoking `BM25/comment`.
- `gated_f1`, `gated_em_pct`: Full-test gated LEMOD-F1 and EM.
- `delta_vs_{bm25,none,rq1_best}_f1`, `p_holm_vs_{bm25,none,rq1_best}`: Paired F1 deltas and Holm-adjusted two-sided $p$-values.
- `triggered_delta_vs_none_f1`, `triggered_p_holm`: Gated F1 gain restricted to triggered targets.
- `hard_delta_vs_{bm25,rq1_best}_f1`, `hard_p_holm_vs_{bm25,rq1_best}`: Hard-stratum deltas retained for completeness.
- `saved_{input,output,total}_tokens_pct`, `saved_local_gpu_time_pct`, `saved_api_cost_pct`: Resource savings relative to unconditional `BM25` under the same stack.

### `results/statistical_tests.csv`
Unified repository-clustered paired bootstrap table ($B = 3{,}000$, seed `20261123`, Holm–Bonferroni $\alpha = 0.05$) covering 2,988 contrasts across RQ3–RQ5, strata (`All`, `Easy`, `Hard`), and metrics (`em`, `lemod_precision`, `lemod_recall`, `lemod_f1`, `bleu_diff`, `crystalbleu_diff`).

---

## 2. Human Evaluation Artifacts (`human_eval/`)

- `human_eval/annotation_guidelines.md`: Stage-1 and Stage-2 rating rubric.
- `human_eval/pairwise_blinded_ratings.csv` (256 rows = 128 pairs × 2 independent raters): Pre-adjudication independent ratings (`item_id`, `rater_id`, `A/B_debt_resolution`, `A/B_behavior_preservation`, optional diagnostic tags, `preference`).
- `human_eval/pairwise_adjudicated.csv` (128 rows): Adjudicated pairwise labels joined with system identities, `noncomment_filter_triggered` flag, method length (`before_chars`), automated metrics (`em`, `lemod_f1`, `bleu_diff`, `crystalbleu_diff`), and directed token edit counts (`tok_ins`, `tok_del`).
- `human_eval/reference_alignment.csv` (49 rows): Stage-2 developer-reference alignment verdicts for all Stage-1 passes with $\mathrm{EM} = 0$, including individual rater verdicts, third-rater adjudication flag, and `ref_diff_lines`.
- `human_eval/population_diff_rates.csv` (34 rows): Full-test raw and whitespace-normalized output difference rates across eligible population pairs (`58,912`) used to compute `Net Win` in Table 8a.

---

## 3. Split Manifests & Trained Models (`data/`, `models/`)

- `data/split_manifests/{python,java}_test_manifest.csv` (`5,745` Python + `9,013` Java rows): Exact test target IDs (`query_id`), `repository`, `difficulty` (`Easy`/`Hard`), `exact_train_comment_match`, and `is_java_ide_stub`.
- `models/{gemma,qwen,mellum,deepseek}_{python,java}_{33f,30f}.joblib` (16 files): `joblib`-serialized Python dictionaries containing:
  - `schema_version`, `model`, `language`, `feature_set` (`33f` or `30f`), `feature_names`, `fit_targets` (`1536`), `fit_candidates` (`4608`), `hyperparameters`, and `estimator` (a `sklearn.pipeline.Pipeline` of `DictVectorizer` → `HistGradientBoostingRegressor`).
