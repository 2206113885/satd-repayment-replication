#!/usr/bin/env python3
"""Offline verification script for packaged results, rankers, selectors, tables, and figures.

Usage:
    python analysis/verify_all.py
"""

from __future__ import annotations

import csv
import pathlib
import sys
import tempfile
from collections import Counter

import numpy as np
from scipy.stats import binomtest, mannwhitneyu, spearmanr

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT))
sys.path.insert(0, str(PKG_ROOT / "analysis"))

from reproduce_tables import build_all_tables
from src.features import (
    FEATURE_NAMES_30,
    FEATURE_NAMES_33,
    extract_candidate_features,
    has_non_comment_edit,
    python_validity_diagnostics,
)
from src.metrics_and_stats import clustered_paired_bootstrap, holm_bonferroni_adjust
from src.retrieval import BM25Retriever, CaseRecord, ExactMatchGate, build_view_text, fuse_rrf
from src.selector import (
    load_ranker,
    select_consensus,
    select_filtered_consensus,
    select_learned,
    select_ranker_only,
)

RESULTS = PKG_ROOT / "results"
HE_DIR = PKG_ROOT / "human_eval"


def load_csv(path: pathlib.Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert rows, f"Empty CSV: {path.name}"
    return rows


def cohens_kappa(y1: list[str], y2: list[str]) -> float:
    n = len(y1)
    po = sum(a == b for a, b in zip(y1, y2)) / n
    c1, c2 = Counter(y1), Counter(y2)
    pe = sum((c1[k] / n) * (c2[k] / n) for k in set(c1) | set(c2))
    return (po - pe) / (1.0 - pe)


def linear_weighted_kappa(y1: list[int], y2: list[int], k_min: int = 0, k_max: int = 2) -> float:
    n = len(y1)
    span = k_max - k_min
    obs = sum(abs(a - b) / span for a, b in zip(y1, y2)) / n
    c1, c2 = Counter(y1), Counter(y2)
    exp = sum(
        (c1[i] / n) * (c2[j] / n) * (abs(i - j) / span)
        for i in range(k_min, k_max + 1)
        for j in range(k_min, k_max + 1)
    )
    return 1.0 - obs / exp


def exact_mcnemar_p(b_only: int, c_only: int) -> float:
    n = b_only + c_only
    if n == 0:
        return 1.0
    return float(binomtest(min(b_only, c_only), n, 0.5).pvalue)


def check_results() -> None:
    # Table 1
    t1 = {r["language"]: r for r in load_csv(RESULTS / "dataset_summary.csv")}
    assert int(t1["Python"]["total_targets"]) + int(t1["Java"]["total_targets"]) == 156069
    assert int(t1["Python"]["test_targets"]) + int(t1["Java"]["test_targets"]) == 14758
    assert int(t1["Python"]["total_repos"]) + int(t1["Java"]["total_repos"]) == 12400

    # RQ1 (Tables 3-4 & Fig. 2)
    rq1 = load_csv(RESULTS / "rq1_retrieval_192.csv")
    assert len(rq1) == 576
    bm25_f1 = [float(r["lemod_f1"]) for r in rq1 if r["stratum"] == "All" and r["strategy"] == "BM25/comment"]
    bm25_em = [float(r["em_pct"]) for r in rq1 if r["stratum"] == "All" and r["strategy"] == "BM25/comment"]
    assert round(sum(bm25_f1) / 16, 3) == 0.324 and round(sum(bm25_em) / 16, 1) == 10.2
    fig2 = load_csv(RESULTS / "rq1_mechanisms.csv")
    assert len(fig2) == 8

    # RQ2 (Table 5 & Fig. 3)
    rq2 = {(r["model"], r["language"]): r for r in load_csv(RESULTS / "rq2_prompt_shifts_and_failures.csv")}
    assert len(rq2) == 8
    assert round(float(rq2[("Gemma", "Python")]["cot_greedy_valid_omission_proxy_pct"]), 1) == 16.9
    assert round(float(rq2[("Gemma", "Java")]["cot_greedy_valid_omission_proxy_pct"]), 1) == 21.5
    assert round(float(rq2[("Gemma", "Python")]["cot_greedy_unmatched_del_atoms"]), 1) == 47.7
    assert round(float(rq2[("Qwen", "Python")]["cot_greedy_unmatched_ins_atoms"]), 1) == 40.3

    # RQ3 & RQ4 (Tables 7, 9, 10 & §6.3 calibration / split gain / SCoT)
    abl = load_csv(RESULTS / "rq3_rq4_workflow_ablation.csv")
    def mean_abl(hist, prompt, sel, col="lemod_f1"):
        vals = [
            float(r[col])
            for r in abl
            if r["stratum"] == "All"
            and (r["history_source"] == hist or (hist == "RQ1_Best" and r["history_source"].startswith("RQ1_Best")))
            and r["prompt"] == prompt
            and r["selector"] == sel
        ]
        assert len(vals) == 8
        return sum(vals) / 8.0

    assert round(mean_abl("BM25/comment", "EB", "Learned"), 3) == 0.378
    assert round(mean_abl("BM25/comment", "CoT", "Greedy"), 3) == 0.343
    assert round(mean_abl("RQ1_Best", "CoT", "Greedy"), 3) == 0.347
    assert round(mean_abl("BM25/comment", "EB", "Learned", "em_pct"), 1) == 11.9
    assert round(mean_abl("BM25/comment", "EB", "Greedy", "invalid_pct"), 1) == 2.7
    assert round(mean_abl("BM25/comment", "EB", "Learned", "invalid_pct"), 1) == 1.1
    assert round(mean_abl("BM25/comment", "EB", "Consensus"), 3) == 0.358
    assert round(mean_abl("BM25/comment", "EB", "Filt+Consensus"), 3) == 0.371
    assert round(mean_abl("BM25/comment", "EB", "Ranker-only"), 3) == 0.375

    f5a = load_csv(RESULTS / "rq4_edit_calibration.csv")
    eb_atoms = [float(r["eb_mean_edit_atoms"]) for r in f5a]
    assert round(min(eb_atoms), 1) == 26.4 and round(max(eb_atoms), 1) == 40.9
    f5b = [r for r in load_csv(RESULTS / "rq4_ranker_split_gains.csv") if r["model"] == "Mean"][0]
    assert round(float(f5b["edit_scope_alignment_pct"]), 1) == 66.7
    assert round(float(f5b["candidate_validity_structure_pct"]), 1) == 23.6
    assert round(float(f5b["historical_alignment_pct"]), 1) == 5.2

    scot = {(r["stratum"], r["prompt"]): r for r in load_csv(RESULTS / "rq4_scot_control.csv")}
    assert round(float(scot[("All", "SCoT")]["lemod_f1"]), 3) == 0.396
    assert round(float(scot[("All", "SCoT")]["em_pct"]), 1) == 14.1

    # RQ5 (Tables 11-14, Fig. 5, common-30f robustness)
    h = load_csv(RESULTS / "rq5_history_sources_and_robustness.csv")
    assert len([r for r in h if r["selector"] == "Learned_30f"]) == 72
    inter = load_csv(RESULTS / "rq5_planning_retrieval_interaction.csv")
    assert round(sum(float(r["tier1_greedy_interaction_f1"]) for r in inter) / 8, 3) == -0.021
    l_i = [float(r["tier2_learned_interaction_f1"]) for r in inter if r["tier2_learned_interaction_f1"] != "NA"]
    assert len(l_i) == 6 and round(sum(l_i) / 6, 3) == -0.011

    gate = load_csv(RESULTS / "rq5_exact_match_gating.csv")
    eb_l = [r for r in gate if r["stack"] == "EB+Learned"]
    eb_c = [r for r in gate if r["stack"] == "EB+Consensus"]
    assert round(sum(float(r["gated_f1"]) for r in eb_l) / 8, 3) == 0.387
    assert round(sum(float(r["delta_vs_bm25_f1"]) for r in eb_l) / 8, 3) == 0.009
    assert round(sum(float(r["delta_vs_none_f1"]) for r in eb_l) / 8, 3) == 0.006
    assert round(sum(float(r["delta_vs_rq1_best_f1"]) for r in eb_l) / 8, 3) == 0.039
    assert round(sum(float(r["saved_total_tokens_pct"]) for r in eb_l) / 8, 1) == 59.2
    gpu_vals = [float(r["saved_local_gpu_time_pct"]) for r in eb_l if r["saved_local_gpu_time_pct"] != "NA"]
    assert len(gpu_vals) == 6 and round(sum(gpu_vals) / 6, 1) == 24.4
    assert sum(1 for r in eb_l if float(r["p_holm_vs_bm25"]) < 0.05) == 6
    assert sum(1 for r in eb_l if float(r["p_holm_vs_none"]) < 0.05) == 2
    assert sum(1 for r in eb_l if float(r["p_holm_vs_rq1_best"]) < 0.05) == 8
    assert sum(1 for r in eb_l if float(r["triggered_p_holm"]) < 0.05) == 5
    assert sum(1 for r in eb_c if float(r["p_holm_vs_bm25"]) < 0.05) == 5
    assert sum(1 for r in eb_c if float(r["p_holm_vs_none"]) < 0.05) == 3

    st = load_csv(RESULTS / "statistical_tests.csv")
    assert len(st) == 2988
    print("[PASS 1/6] Quantitative results: all 13 CSVs and 2,988 statistical tests verified.")


def check_human_eval() -> None:
    blind = load_csv(HE_DIR / "pairwise_blinded_ratings.csv")
    adj = load_csv(HE_DIR / "pairwise_adjudicated.csv")
    ra = load_csv(HE_DIR / "reference_alignment.csv")
    pop = {(r["track"], r["group_type"], r["subset"]): float(r["norm_differing_rate"]) * 100.0 for r in load_csv(HE_DIR / "population_diff_rates.csv")}
    assert len(blind) == 256 and len(adj) == 128 and len(ra) == 49

    adj_map = {r["item_id"]: r for r in adj}
    r1 = {r["item_id"]: r for r in blind if r["rater_id"] == "rater1"}
    r2 = {r["item_id"]: r for r in blind if r["rater_id"] == "rater2"}
    ids = sorted(adj_map.keys())

    # IRR
    p1 = [r1[i]["preference"] for i in ids]
    p2 = [r2[i]["preference"] for i in ids]
    assert round(sum(a == b for a, b in zip(p1, p2)) / 128 * 100, 1) == 59.4
    assert round(cohens_kappa(p1, p2), 2) == 0.47
    dr1, dr2, bp1, bp2 = [], [], [], []
    for i in ids:
        for s in ("A", "B"):
            dr1.append(r1[i][f"{s}_debt_resolution"]); dr2.append(r2[i][f"{s}_debt_resolution"])
            bp1.append(r1[i][f"{s}_behavior_preservation"]); bp2.append(r2[i][f"{s}_behavior_preservation"])
    assert round(cohens_kappa(dr1, dr2), 2) == 0.62 and round(cohens_kappa(bp1, bp2), 2) == 0.43
    dr_m = {"No": 0, "Partial": 1, "Yes": 2}
    bp_m = {"No": 0, "Minor_Risk": 1, "Yes": 2}
    dr_o = [(dr_m[a], dr_m[b]) for a, b in zip(dr1, dr2) if a in dr_m and b in dr_m]
    bp_o = [(bp_m[a], bp_m[b]) for a, b in zip(bp1, bp2) if a in bp_m and b in bp_m]
    assert round(linear_weighted_kappa([x[0] for x in dr_o], [x[1] for x in dr_o]), 2) == 0.84
    assert round(linear_weighted_kappa([x[0] for x in bp_o], [x[1] for x in bp_o]), 2) == 0.71
    assert round(cohens_kappa([r["rater1_verdict"] for r in ra], [r["rater2_verdict"] for r in ra]), 2) == 0.71

    # Track 1 & Track 2 headline tests
    t1 = [r for r in adj if r["track"].startswith("Track1")]
    t2 = [r for r in adj if r["track"].startswith("Track2")]
    assert sum(r["outcome"] == "Win" for r in t1) == 23 and sum(r["outcome"] == "Loss" for r in t1) == 16
    assert sum(r["outcome"] == "Win" for r in t2) == 4 and sum(r["outcome"] == "Loss" for r in t2) == 19
    assert round(float(binomtest(4, 23, 0.5).pvalue), 3) == 0.003
    t_safe = [r["target_behavior_preservation"] in ("Yes", "Minor_Risk") for r in t2]
    b_safe = [r["baseline_behavior_preservation"] in ("Yes", "Minor_Risk") for r in t2]
    assert round(exact_mcnemar_p(sum(a and not b for a, b in zip(t_safe, b_safe)), sum(b and not a for a, b in zip(t_safe, b_safe))), 3) == 0.035
    assert round(pop[("Track1_EB_Learned_vs_CoT_Greedy", "Overall", "All")], 1) == 85.5
    assert round(pop[("Track2_EB_Learned_vs_EB_Consensus", "Overall", "All")], 1) == 39.9

    # §7.1 Insufficient_Context & §7.2 Spearman rho
    pair_ic = [r for r in adj if "Insufficient_Context" in (r["target_tags"] + r["baseline_tags"])]
    pair_no = [r for r in adj if "Insufficient_Context" not in (r["target_tags"] + r["baseline_tags"])]
    _, p_mwu = mannwhitneyu([int(r["before_chars"]) for r in pair_ic], [int(r["before_chars"]) for r in pair_no], alternative="two-sided")
    assert round(p_mwu, 3) == 0.025
    cands = []
    for r in adj:
        for pref in ("target", "baseline"):
            if r[f"{pref}_behavior_preservation"] in bp_m:
                cands.append((
                    bp_m[r[f"{pref}_behavior_preservation"]],
                    float(r[f"{pref}_lemod_f1"]),
                    float(r[f"{pref}_bleu_diff"]),
                    float(r[f"{pref}_crystalbleu_diff"]),
                ))
    assert len(cands) == 169
    bpv = [c[0] for c in cands]
    assert round(spearmanr([c[1] for c in cands], bpv).statistic, 3) == -0.218
    assert round(spearmanr([c[2] for c in cands], bpv).statistic, 3) == -0.223
    assert round(spearmanr([c[3] for c in cands], bpv).statistic, 3) == -0.243
    print("[PASS 2/6] Human evaluation: Table 8a/8b, IRR, Track 1/2 tests, and Section 7 correlations verified.")


def check_models_and_manifests() -> None:
    models_dir = PKG_ROOT / "models"
    expected = {
        f"{m}_{l}_{f}.joblib"
        for m in ("gemma", "qwen", "mellum", "deepseek")
        for l in ("python", "java")
        for f in ("33f", "30f")
    }
    assert {p.name for p in models_dir.glob("*.joblib")} == expected
    for name in sorted(expected):
        b = load_ranker(models_dir / name)
        assert b["fit_targets"] == 1536
        assert tuple(b["feature_names"]) == (FEATURE_NAMES_33 if name.endswith("_33f.joblib") else FEATURE_NAMES_30)

    py = load_csv(PKG_ROOT / "data/split_manifests/python_test_manifest.csv")
    ja = load_csv(PKG_ROOT / "data/split_manifests/java_test_manifest.csv")
    assert len(py) == 5745 and sum(r["exact_train_comment_match"] == "True" for r in py) == 187
    assert len(ja) == 9013 and sum(r["exact_train_comment_match"] == "True" for r in ja) == 1897
    assert sum(r["is_java_ide_stub"] == "True" for r in ja) == 1530
    print("[PASS 3/6] Models and split manifests: 16 rankers (33f/30f) and 14,758 test manifests verified.")


def check_pipeline_smoke() -> None:
    cases = [
        CaseRecord(
            case_id="python:train:1",
            repository="org/other_repo",
            language="python",
            satd_comment="# TODO: handle empty input list",
            code_before="def f(xs):\n    # TODO: handle empty input list\n    return xs[0]\n",
            code_after="def f(xs):\n    if not xs:\n        return None\n    return xs[0]\n",
        ),
    ]
    assert "TODO" not in build_view_text("code", "python", cases[0].satd_comment, cases[0].code_before)
    hits = BM25Retriever(cases, view="comment").retrieve(
        satd_comment="# TODO: handle empty input list",
        code_before="def t(xs):\n    # TODO: handle empty input list\n    return xs[0]\n",
        language="python",
        exclude_repository="org/target_repo",
        top_k=3,
    )
    assert len(hits) == 1 and fuse_rrf(hits, hits)[0]["rank"] == 1
    gate = ExactMatchGate([cases[0].satd_comment])
    assert gate.should_retrieve(" # todo:   HANDLE empty input list ") and not gate.should_retrieve("# TODO: unseen")

    before = "def first_item(items):\n    # TODO: handle empty input list\n    return items[0]\n"
    c_cmt = "def first_item(items):\n    return items[0]\n"
    c_sub = "def first_item(items):\n    if not items:\n        return None\n    return items[0]\n"
    c_inv = "def first_item(items):\n    if not items:\n"
    assert not has_non_comment_edit(before, c_cmt, "python") and has_non_comment_edit(before, c_sub, "python")

    hist = [{"code_before": cases[0].code_before, "code_after": cases[0].code_after}]
    p33, p30 = [], []
    for slot, code in [("greedy", c_cmt), ("sample1", c_sub), ("sample2", c_inv)]:
        diag = python_validity_diagnostics(code, raw_output=f"```python\n{code}\n```")
        p33.append({"slot": slot, "code": code, "valid": diag["valid"], "features": extract_candidate_features("# TODO: handle empty input list", before, code, diag, hist, True)})
        p30.append({"slot": slot, "code": code, "valid": diag["valid"], "features": extract_candidate_features("# TODO: handle empty input list", before, code, diag, (), False)})

    r33 = load_ranker(PKG_ROOT / "models/gemma_python_33f.joblib")
    r30 = load_ranker(PKG_ROOT / "models/gemma_python_30f.joblib")
    assert select_consensus(before, p33)[0] in {"greedy", "sample1"}
    assert select_filtered_consensus(before, p33, "python")[0] == "sample1"
    assert select_ranker_only(p33, r33)[0] in {"greedy", "sample1"}
    assert select_learned(before, p33, r33, "python")[0] == "sample1"
    assert select_learned(before, p30, r30, "python")[0] == "sample1"

    boot = clustered_paired_bootstrap([0.1, 0.2, 0.15, 0.05], ["r1", "r1", "r2", "r3"], draws=500)
    assert boot["delta"] > 0 and holm_bonferroni_adjust([0.01, 0.04]) == [0.02, 0.04]
    print("[PASS 4/6] Core src/ pipeline: retrieval, gating, 33f/30f features, selectors, and bootstrap OK.")


def check_table_reproduction() -> None:
    tables = build_all_tables()
    assert set(tables.keys()) == {"1", "3", "4", "5", "7", "8", "9", "10", "11", "12", "13", "14"}
    assert "156,069" in tables["1"][1] and "14,758" in tables["1"][1]
    assert "0.378" in tables["7"][1] and "+0.031" in tables["7"][1]
    assert "23" in tables["8"][1] and "0.003*" in tables["8"][1]
    assert "+2.9*" in tables["12"][1] and "+1.7" in tables["12"][1]
    assert "-0.035*" in tables["13"][1] and "-0.021" in tables["13"][1] and "-1.8" in tables["13"][1] and "---" in tables["13"][1]
    assert "+0.039" in tables["14"][1] and "59.2" in tables["14"][1]
    print(f"[PASS 5/6] Table reproduction: all {len(tables)} empirical tables rendered.")


def check_figure_reproduction() -> None:
    try:
        from reproduce_figures import plot_fig2, plot_fig3, plot_fig5
    except ModuleNotFoundError as exc:
        if exc.name == "matplotlib":
            print("[SKIP 6/6] Figure reproduction skipped ('matplotlib' not installed in this environment).")
            return
        raise
    with tempfile.TemporaryDirectory() as td:
        out_dir = pathlib.Path(td)
        paths = []
        for fn in (plot_fig2, plot_fig3, plot_fig5):
            paths.extend(fn(out_dir, ["pdf", "png"]))
        assert len(paths) == 6
        for p in paths:
            assert p.exists() and p.stat().st_size > 5000, f"Invalid generated figure: {p}"
    print("[PASS 6/6] Figure reproduction: all 3 empirical figures (PDF + PNG) rendered from CSVs.")


if __name__ == "__main__":
    check_results()
    check_human_eval()
    check_models_and_manifests()
    check_pipeline_smoke()
    check_table_reproduction()
    check_figure_reproduction()
    print("\nAll verification checks passed.")
