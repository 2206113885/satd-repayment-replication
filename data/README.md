# Benchmark Dataset and Split Manifests

This study builds on the repository-disjoint Python and Java SATD repayment benchmark released by Sheikhaei et al. (*ACM Transactions on Software Engineering and Methodology*, 2026).

To keep this repository lightweight and avoid redistributing third-party source archives, we provide target manifests under `data/split_manifests/` and instructions for obtaining the upstream splits.

## Included Manifests (`data/split_manifests/`)

- `python_test_manifest.csv` (`5,745` rows across `717` repositories: `2,490` Easy, `3,255` Hard; `187` verbatim Train-comment matches = `3.26%`)
- `java_test_manifest.csv` (`9,013` rows across `517` repositories: `4,384` Easy, `4,629` Hard; `1,897` verbatim Train-comment matches = `21.05%`, including `1,530` Eclipse IDE auto-generated stubs and `367` non-stub exact matches)

Each manifest lists:
- `query_id`: target identifier (`{language}:test:{rand_index}`)
- `repository`: GitHub `owner/repo`
- `difficulty`: `Easy` ($\le 2$ inserted reference lines) or `Hard` ($\ge 3$ inserted reference lines)
- `exact_train_comment_match`: whether the lowercased, whitespace-normalized target SATD comment appears verbatim in the same-language Train split (Exact-Match Gate trigger)
- `is_java_ide_stub`: whether an exact-match Java target is an Eclipse auto-generated method stub (`auto-generated`)

## Obtaining Upstream Splits (Optional, Only Needed to Re-run LLM Inference)

All paper tables, figures, statistical tests, and human-evaluation analyses reproduce offline without the raw pickles. To re-run retrieval indexing or LLM generation from scratch:

1. Download the official Python and Java repository-disjoint splits (`df3_train.pkl.gz`, `df3_dev.pkl.gz`, `df3_test.pkl.gz`) from Sheikhaei et al.'s replication package (ACM TOSEM 2026) and place them under:
   - `data/raw/Python/df3_{train,dev,test}.pkl.gz` (`50,075` / `2,902` / `5,745` targets)
   - `data/raw/Java/df3_{train,dev,test}.pkl.gz` (`83,211` / `5,123` / `9,013` targets)
2. Verify split counts against `results/dataset_summary.csv` and `data/split_manifests/`.
3. The upstream evaluation script (`SATD_tool.py`) is bundled at `src/official_eval/SATD_tool.py`.
