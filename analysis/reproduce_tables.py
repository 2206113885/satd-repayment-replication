#!/usr/bin/env python3
"""Reproduce all empirical tables (Tables 1, 3-5, 7-14) from packaged CSVs.

Tables 2 and 6 are specification tables defined in configs/experiment_manifest.yaml
and src/features.py. All empirical tables are generated from results/*.csv and
human_eval/*.csv.

Usage:
    python analysis/reproduce_tables.py
    python analysis/reproduce_tables.py --table 14
    python analysis/reproduce_tables.py --out-dir outputs/tables
"""

from __future__ import annotations

import argparse
import csv
import pathlib
from collections import Counter

import numpy as np
from scipy.stats import binomtest

PKG_ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = PKG_ROOT / "results"
HUMAN_EVAL = PKG_ROOT / "human_eval"

MODELS = ["Gemma", "Qwen", "Mellum", "DeepSeek"]
LANGUAGES = ["Python", "Java"]
PANELS = [(m, l) for m in MODELS for l in LANGUAGES]
RQ1_STRATEGIES = [
    "Zero-shot",
    "Static",
    "Random",
    "BM25/comment",
    "Dense/comment",
    "Hybrid/comment",
    "BM25/combined",
    "Dense/combined",
    "Hybrid/combined",
    "BM25/code",
    "Dense/code",
    "Hybrid/code",
]


def load_csv(path: pathlib.Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def load_stat_index() -> dict[tuple[str, str, str, str, str], dict]:
    rows = load_csv(RESULTS / "statistical_tests.csv")
    return {
        (r["comparison"], r["model"], r["language"], r["stratum"], r["metric"]): r
        for r in rows
    }


def fmt_md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def star(sig: bool) -> str:
    return "*" if sig else ""


def fmt_signed(val: float, dec: int = 3, is_sig: bool = False) -> str:
    if abs(val) < 0.5 * (10 ** -dec):
        val = 0.0
    sign = "+" if val > 0 else ("-" if val < 0 else "+")
    if val == 0.0:
        return f"+{0.0:.{dec}f}{star(is_sig)}"
    return f"{sign}{abs(val):.{dec}f}{star(is_sig)}"


def exact_mcnemar_p(b_only: int, c_only: int) -> float:
    n = b_only + c_only
    if n == 0:
        return 1.0
    return float(binomtest(min(b_only, c_only), n, 0.5).pvalue)


def table_1() -> tuple[str, str]:
    rows_raw = {r["language"]: r for r in load_csv(RESULTS / "dataset_summary.csv")}
    headers = [
        "Language",
        "Train Targets",
        "Train Repos",
        "Dev Targets",
        "Dev Repos",
        "Test Targets",
        "Test Repos",
        "Easy",
        "Hard",
        "Total Targets",
        "Total Repos",
    ]
    out = []
    totals = [0] * 10
    keys = [
        "train_targets",
        "train_repos",
        "dev_targets",
        "dev_repos",
        "test_targets",
        "test_repos",
        "test_easy_targets",
        "test_hard_targets",
        "total_targets",
        "total_repos",
    ]
    for lang in LANGUAGES:
        r = rows_raw[lang]
        vals = [int(r[k]) for k in keys]
        totals = [a + b for a, b in zip(totals, vals)]
        out.append([lang] + [f"{v:,}" for v in vals])
    out.append(["Total"] + [f"{v:,}" for v in totals])
    return "Table 1: Dataset Statistics and Test Difficulty Strata", fmt_md_table(headers, out)


def table_rq1(language: str, table_num: int) -> tuple[str, str]:
    rows_raw = [
        r
        for r in load_csv(RESULTS / "rq1_retrieval_192.csv")
        if r["language"] == language and r["stratum"] == "All"
    ]
    by = {(r["prompt"], r["strategy"], r["model"]): r for r in rows_raw}
    headers = [
        "Prompt",
        "Strategy",
        "Gemma EM",
        "Gemma F1",
        "Qwen EM",
        "Qwen F1",
        "Mellum EM",
        "Mellum F1",
        "DeepSeek EM",
        "DeepSeek F1",
        "Mean EM",
        "Mean F1",
    ]
    out = []
    for prompt in ["NoExplain", "CoT"]:
        for strat in RQ1_STRATEGIES:
            ems = [float(by[(prompt, strat, m)]["em_pct"]) for m in MODELS]
            f1s = [float(by[(prompt, strat, m)]["lemod_f1"]) for m in MODELS]
            row = [prompt, strat]
            for em, f1 in zip(ems, f1s):
                row.extend([f"{em:.1f}", f"{f1:.3f}"])
            row.extend([f"{np.mean(ems):.1f}", f"{np.mean(f1s):.3f}"])
            out.append(row)
    return f"Table {table_num}: {language} Test EM (%) and LEMOD-F1 Across 12 Strategies", fmt_md_table(headers, out)


def table_5() -> tuple[str, str]:
    by = {(r["model"], r["language"]): r for r in load_csv(RESULTS / "rq2_prompt_shifts_and_failures.csv")}
    headers = [
        "Panel",
        "dF1",
        "dP (pp)",
        "dR (pp)",
        "dEM (pp)",
        "d(Z+C) (pp)",
        "dInvalid (pp)",
        "EM Gained (% Z+C)",
        "EM Lost (CoT F1)",
    ]
    out = []
    for m, l in PANELS:
        r = by[(m, l)]
        out.append([
            f"{m} {l}",
            f"{float(r['delta_f1_cot_minus_noexplain']):+.3f}",
            f"{float(r['delta_precision_pp']):+.1f}",
            f"{float(r['delta_recall_pp']):+.1f}",
            f"{float(r['delta_em_pp']):+.1f}",
            f"{float(r['delta_passive_zc_pp']):+.1f}",
            f"{float(r['delta_invalid_pp']):+.1f}",
            f"{int(r['em_gained_count'])} ({float(r['em_gained_from_zc_pct']):.1f}%)",
            f"{int(r['em_lost_count'])} ({float(r['em_lost_mean_cot_f1']):.2f})",
        ])
    return "Table 5: Prompting Shifts from NoExplain to CoT Under BM25/comment", fmt_md_table(headers, out)


def table_7(stats: dict) -> tuple[str, str]:
    rows_raw = load_csv(RESULTS / "rq3_rq4_workflow_ablation.csv")
    by = {
        (r["model"], r["language"], r["stratum"], r["history_source"], r["prompt"], r["selector"]): r
        for r in rows_raw
    }
    best_name = {}
    for r in rows_raw:
        if r["stratum"] == "All" and r["history_source"].startswith("RQ1_Best ("):
            best_name[(r["model"], r["language"])] = r["history_source"][len("RQ1_Best (") : -1]

    headers = [
        "Panel",
        "RQ1 Best",
        "EM CoT+G",
        "EM Best",
        "EM EB+L",
        "F1 CoT+G",
        "F1 Best",
        "F1 EB+L",
        "dF1 vs CoT+G",
        "dF1 vs Best (All)",
        "dF1 vs Best (Easy)",
        "dF1 vs Best (Hard)",
    ]
    out = []
    agg = [[] for _ in range(10)]
    for m, l in PANELS:
        bsrc = f"RQ1_Best ({best_name[(m, l)]})"
        cotg = by[(m, l, "All", "BM25/comment", "CoT", "Greedy")]
        best = by[(m, l, "All", bsrc, "CoT", "Greedy")]
        ebl = by[(m, l, "All", "BM25/comment", "EB", "Learned")]

        st_cotg = stats[("EB+Learned_vs_CoT+Greedy", m, l, "All", "lemod_f1")]
        st_all = stats[("EB+Learned_vs_RQ1_Best", m, l, "All", "lemod_f1")]
        st_easy = stats[("EB+Learned_vs_RQ1_Best", m, l, "Easy", "lemod_f1")]
        st_hard = stats[("EB+Learned_vs_RQ1_Best", m, l, "Hard", "lemod_f1")]

        vals = [
            float(cotg["em_pct"]),
            float(best["em_pct"]),
            float(ebl["em_pct"]),
            float(cotg["lemod_f1"]),
            float(best["lemod_f1"]),
            float(ebl["lemod_f1"]),
            float(st_cotg["delta"]),
            float(st_all["delta"]),
            float(st_easy["delta"]),
            float(st_hard["delta"]),
        ]
        for i, v in enumerate(vals):
            agg[i].append(v)

        out.append([
            f"{m} {l}",
            best_name[(m, l)],
            f"{vals[0]:.1f}",
            f"{vals[1]:.1f}",
            f"{vals[2]:.1f}",
            f"{vals[3]:.3f}",
            f"{vals[4]:.3f}",
            f"{vals[5]:.3f}",
            fmt_signed(vals[6], 3, st_cotg["significant"] == "True"),
            fmt_signed(vals[7], 3, st_all["significant"] == "True"),
            fmt_signed(vals[8], 3, st_easy["significant"] == "True"),
            fmt_signed(vals[9], 3, st_hard["significant"] == "True"),
        ])

    means = [float(np.mean(x)) for x in agg]
    out.append([
        "Mean",
        "---",
        f"{means[0]:.1f}",
        f"{means[1]:.1f}",
        f"{means[2]:.1f}",
        f"{means[3]:.3f}",
        f"{means[4]:.3f}",
        f"{means[5]:.3f}",
        fmt_signed(means[6], 3),
        fmt_signed(means[7], 3),
        fmt_signed(means[8], 3),
        fmt_signed(means[9], 3),
    ])
    return "Table 7: Overall Effectiveness of EB + Learned vs. CoT + Greedy and RQ1 Best", fmt_md_table(headers, out)


def table_8() -> tuple[str, str]:
    adj = load_csv(HUMAN_EVAL / "pairwise_adjudicated.csv")
    pop = {
        (r["track"], r["group_type"], r["subset"]): float(r["norm_differing_rate"]) * 100.0
        for r in load_csv(HUMAN_EVAL / "population_diff_rates.csv")
    }
    ra = load_csv(HUMAN_EVAL / "reference_alignment.csv")

    def summarize(rows: list[dict], diff_pct: float | None) -> list[str]:
        n = len(rows)
        w = sum(r["outcome"] == "Win" for r in rows)
        t = sum(r["outcome"] == "Tie" for r in rows)
        l = sum(r["outcome"] == "Loss" for r in rows)
        u = sum(r["outcome"] == "Undecidable" for r in rows)
        p_sign = float(binomtest(min(w, l), w + l, 0.5).pvalue) if (w + l) > 0 else 1.0
        nw = f"{diff_pct * (w - l) / n:+.1f}" if diff_pct is not None else "---"
        if nw == "-0.0" or nw == "+0.0":
            nw = "0.0"
        dr_t = sum(r["target_debt_resolution"] == "Yes" for r in rows) / n * 100.0
        dr_b = sum(r["baseline_debt_resolution"] == "Yes" for r in rows) / n * 100.0
        bs_t = sum(r["target_behavior_preservation"] in ("Yes", "Minor_Risk") for r in rows) / n * 100.0
        bs_b = sum(r["baseline_behavior_preservation"] in ("Yes", "Minor_Risk") for r in rows) / n * 100.0
        t_safe = [r["target_behavior_preservation"] in ("Yes", "Minor_Risk") for r in rows]
        b_safe = [r["baseline_behavior_preservation"] in ("Yes", "Minor_Risk") for r in rows]
        p_bs = exact_mcnemar_p(
            sum(a and not b for a, b in zip(t_safe, b_safe)),
            sum(b and not a for a, b in zip(t_safe, b_safe)),
        )
        df1 = float(np.mean([float(r["target_lemod_f1"]) - float(r["baseline_lemod_f1"]) for r in rows]))
        return [
            str(n),
            f"{diff_pct:.1f}" if diff_pct is not None else "---",
            str(w),
            str(t),
            str(l),
            str(u),
            f"{p_sign:.3f}{star(p_sign < 0.05)}",
            nw,
            f"{dr_t:.1f} / {dr_b:.1f}",
            f"{bs_t:.1f} / {bs_b:.1f}{star(p_bs < 0.05)}",
            f"{df1:+.3f}",
        ]

    t1 = [r for r in adj if r["track"].startswith("Track1")]
    t2 = [r for r in adj if r["track"].startswith("Track2")]
    k1 = "Track1_EB_Learned_vs_CoT_Greedy"
    k2 = "Track2_EB_Learned_vs_EB_Consensus"

    headers_a = [
        "Track / Subset",
        "N",
        "Diff. (%)",
        "Win",
        "Tie",
        "Loss",
        "Undec.",
        "p",
        "Net Win (%)",
        "Debt Resolution (T/B)",
        "Behavior Pres. (T/B)",
        "dF1",
    ]
    rows_a = [
        ["Track 1: All"] + summarize(t1, pop[(k1, "Overall", "All")]),
        ["Track 1: Easy"] + summarize([r for r in t1 if r["difficulty"] == "Easy"], pop[(k1, "Difficulty", "Easy")]),
        ["Track 1: Hard"] + summarize([r for r in t1 if r["difficulty"] == "Hard"], pop[(k1, "Difficulty", "Hard")]),
        ["Track 1: Python"] + summarize([r for r in t1 if r["language"] == "Python"], pop[(k1, "Language", "Python")]),
        ["Track 1: Java"] + summarize([r for r in t1 if r["language"] == "Java"], pop[(k1, "Language", "Java")]),
        ["Track 2: All"] + summarize(t2, pop[(k2, "Overall", "All")]),
        ["Track 2: Easy"] + summarize([r for r in t2 if r["difficulty"] == "Easy"], pop[(k2, "Difficulty", "Easy")]),
        ["Track 2: Hard"] + summarize([r for r in t2 if r["difficulty"] == "Hard"], pop[(k2, "Difficulty", "Hard")]),
        ["Track 2: Python"] + summarize([r for r in t2 if r["language"] == "Python"], pop[(k2, "Language", "Python")]),
        ["Track 2: Java"] + summarize([r for r in t2 if r["language"] == "Java"], pop[(k2, "Language", "Java")]),
        ["Track 2: Filter triggered"] + summarize([r for r in t2 if r["noncomment_filter_triggered"] == "True"], None),
        ["Track 2: No filter"] + summarize([r for r in t2 if r["noncomment_filter_triggered"] == "False"], None),
    ]

    headers_b = [
        "Reference Alignment Verdict",
        "All (N=49)",
        "Easy (n=28)",
        "Hard (n=21)",
        "Track 1 (n=29)",
        "Track 2 (n=20)",
        "Mean F1",
    ]
    verdicts = [
        ("Matches_Reference_Intent", "Matches reference intent"),
        ("Valid_Alternative_Solution", "Valid alternative solution"),
        ("Reference_Contains_Unrelated_Edits", "Reference has unrelated edits"),
        ("Divergent_From_Repo_Intent", "Divergent from repo intent"),
    ]
    rows_b = []
    for code, label in verdicts:
        sub = [r for r in ra if r["final_verdict"] == code]
        c_all = len(sub)
        c_easy = sum(r["difficulty"] == "Easy" for r in sub)
        c_hard = sum(r["difficulty"] == "Hard" for r in sub)
        c_t1 = sum(r["track"].startswith("Track1") for r in sub)
        c_t2 = sum(r["track"].startswith("Track2") for r in sub)
        mf1 = float(np.mean([float(r["lemod_f1"]) for r in sub]))
        rows_b.append([
            label,
            f"{c_all} ({c_all / 49 * 100:.1f}%)",
            f"{c_easy} ({c_easy / 28 * 100:.1f}%)",
            f"{c_hard} ({c_hard / 21 * 100:.1f}%)",
            f"{c_t1} ({c_t1 / 29 * 100:.1f}%)",
            f"{c_t2} ({c_t2 / 20 * 100:.1f}%)",
            f"{mf1:.3f}",
        ])

    body = (
        "### (a) Stage 1: Pairwise Preference and Semantic Quality Evaluation (N=128)\n\n"
        + fmt_md_table(headers_a, rows_a)
        + "\n\n### (b) Stage 2: Reference Alignment of Stage-1 Passes with EM=0 (N=49)\n\n"
        + fmt_md_table(headers_b, rows_b)
    )
    return "Table 8: Two-stage human evaluation under BM25/comment retrieval", body


def table_9() -> tuple[str, str]:
    rows_raw = [
        r
        for r in load_csv(RESULTS / "rq3_rq4_workflow_ablation.csv")
        if r["stratum"] == "All" and r["history_source"] == "BM25/comment"
    ]
    by = {(r["model"], r["language"], r["prompt"], r["selector"]): r for r in rows_raw}
    headers = [
        "Model",
        "Prompt",
        "Selector",
        "Py EM",
        "Py P",
        "Py R",
        "Py F1",
        "Ja EM",
        "Ja P",
        "Ja R",
        "Ja F1",
    ]
    out = []
    for m in MODELS:
        for pr in ["CoT", "EB"]:
            for sel in ["Consensus", "Learned"]:
                py = by[(m, "Python", pr, sel)]
                ja = by[(m, "Java", pr, sel)]
                out.append([
                    m,
                    pr,
                    sel,
                    f"{float(py['em_pct']):.1f}",
                    f"{float(py['lemod_precision']):.3f}",
                    f"{float(py['lemod_recall']):.3f}",
                    f"{float(py['lemod_f1']):.3f}",
                    f"{float(ja['em_pct']):.1f}",
                    f"{float(ja['lemod_precision']):.3f}",
                    f"{float(ja['lemod_recall']):.3f}",
                    f"{float(ja['lemod_f1']):.3f}",
                ])
    return "Table 9: Prompt and Candidate Selection Ablation Under BM25/comment", fmt_md_table(headers, out)


def table_10(stats: dict) -> tuple[str, str]:
    rows_raw = [
        r
        for r in load_csv(RESULTS / "rq3_rq4_workflow_ablation.csv")
        if r["stratum"] == "All" and r["history_source"] == "BM25/comment" and r["prompt"] == "EB"
    ]
    by = {(r["model"], r["language"], r["selector"]): r for r in rows_raw}
    headers = [
        "Panel",
        "Invalid Greedy (%)",
        "Invalid Step 1 (%)",
        "Consensus F1",
        "Filt+Consensus F1",
        "Ranker-only F1",
        "Learned F1",
        "+Step 2 vs Consensus",
        "+Step 2 vs Ranker",
        "+Step 3 vs Filt+Consensus",
    ]
    out = []
    agg = [[] for _ in range(9)]
    for m, l in PANELS:
        g = by[(m, l, "Greedy")]
        c = by[(m, l, "Consensus")]
        fc = by[(m, l, "Filt+Consensus")]
        ro = by[(m, l, "Ranker-only")]
        lr = by[(m, l, "Learned")]
        st_fc = stats[("EB_Filt+Consensus_vs_Consensus", m, l, "All", "lemod_f1")]
        st_ro = stats[("EB_Learned_vs_Ranker-only", m, l, "All", "lemod_f1")]
        st_lr = stats[("EB_Learned_vs_Filt+Consensus", m, l, "All", "lemod_f1")]
        vals = [
            float(g["invalid_pct"]),
            float(lr["invalid_pct"]),
            float(c["lemod_f1"]),
            float(fc["lemod_f1"]),
            float(ro["lemod_f1"]),
            float(lr["lemod_f1"]),
            float(st_fc["delta"]),
            float(st_ro["delta"]),
            float(st_lr["delta"]),
        ]
        for i, v in enumerate(vals):
            agg[i].append(v)
        out.append([
            f"{m} {l}",
            f"{vals[0]:.1f}",
            f"{vals[1]:.1f}",
            f"{vals[2]:.3f}",
            f"{vals[3]:.3f}",
            f"{vals[4]:.3f}",
            f"{vals[5]:.3f}",
            fmt_signed(vals[6], 3, st_fc["significant"] == "True"),
            fmt_signed(vals[7], 3, st_ro["significant"] == "True"),
            fmt_signed(vals[8], 3, st_lr["significant"] == "True"),
        ])
    means = [float(np.mean(x)) for x in agg]
    out.append([
        "Mean",
        f"{means[0]:.1f}",
        f"{means[1]:.1f}",
        f"{means[2]:.3f}",
        f"{means[3]:.3f}",
        f"{means[4]:.3f}",
        f"{means[5]:.3f}",
        fmt_signed(means[6], 3),
        fmt_signed(means[7], 3),
        fmt_signed(means[8], 3),
    ])
    return "Table 10: Candidate Selection Step Ablation Under BM25/comment and EB Planning", fmt_md_table(headers, out)


def table_11(stats: dict) -> tuple[str, str]:
    rows_raw = [
        r
        for r in load_csv(RESULTS / "rq5_history_sources_and_robustness.csv")
        if r["stratum"] == "All" and r["selector"] == "Learned"
    ]
    by = {(r["model"], r["language"], r["history_source"]): r for r in rows_raw}
    headers = [
        "Panel",
        "None F1",
        "Random F1",
        "BM25 F1",
        "BM25-None",
        "BM25-Random",
        "Random-None",
    ]
    out = []
    agg = [[] for _ in range(6)]
    for m, l in PANELS:
        n_f1 = float(by[(m, l, "None")]["lemod_f1"])
        r_f1 = float(by[(m, l, "Random")]["lemod_f1"])
        b_f1 = float(by[(m, l, "BM25")]["lemod_f1"])
        st_bn = stats[("EB+Learned_BM25_vs_None", m, l, "All", "lemod_f1")]
        st_br = stats[("EB+Learned_BM25_vs_Random", m, l, "All", "lemod_f1")]
        st_rn = stats[("EB+Learned_Random_vs_None", m, l, "All", "lemod_f1")]
        vals = [n_f1, r_f1, b_f1, float(st_bn["delta"]), float(st_br["delta"]), float(st_rn["delta"])]
        for i, v in enumerate(vals):
            agg[i].append(v)
        out.append([
            f"{m} {l}",
            f"{vals[0]:.3f}",
            f"{vals[1]:.3f}",
            f"{vals[2]:.3f}",
            fmt_signed(vals[3], 3, st_bn["significant"] == "True"),
            fmt_signed(vals[4], 3, st_br["significant"] == "True"),
            fmt_signed(vals[5], 3, st_rn["significant"] == "True"),
        ])
    means = [float(np.mean(x)) for x in agg]
    out.append([
        "Mean",
        f"{means[0]:.3f}",
        f"{means[1]:.3f}",
        f"{means[2]:.3f}",
        fmt_signed(means[3], 3),
        fmt_signed(means[4], 3),
        fmt_signed(means[5], 3),
    ])
    return "Table 11: Historical Case Sources Under EB + Learned", fmt_md_table(headers, out)


def table_12(stats: dict) -> tuple[str, str]:
    hist_rows = [
        r
        for r in load_csv(RESULTS / "rq5_history_sources_and_robustness.csv")
        if r["stratum"] == "All" and r["history_source"] == "None"
    ]
    by_h = {(r["model"], r["language"], r["selector"]): r for r in hist_rows}
    abl_rows = [
        r
        for r in load_csv(RESULTS / "rq3_rq4_workflow_ablation.csv")
        if r["stratum"] == "All" and r["history_source"].startswith("RQ1_Best (")
    ]
    by_best = {(r["model"], r["language"]): r for r in abl_rows}

    headers = [
        "Panel",
        "Best F1",
        "Greedy F1",
        "Learned F1",
        "dF1 Greedy vs Best",
        "dF1 Learned vs Best",
        "dEM Learned vs Best (pp)",
        "dTokens Input (%)",
        "dTokens Total (%)",
    ]
    out = []
    agg = [[] for _ in range(8)]
    for m, l in PANELS:
        b_f1 = float(by_best[(m, l)]["lemod_f1"])
        g_r = by_h[(m, l, "Greedy")]
        l_r = by_h[(m, l, "Learned")]
        st_g = stats[("None+EB+Greedy_vs_RQ1_Best", m, l, "All", "lemod_f1")]
        st_l = stats[("None+EB+Learned_vs_RQ1_Best", m, l, "All", "lemod_f1")]
        st_em = stats[("None+EB+Learned_vs_RQ1_Best", m, l, "All", "em")]
        vals = [
            b_f1,
            float(g_r["lemod_f1"]),
            float(l_r["lemod_f1"]),
            float(st_g["delta"]),
            float(st_l["delta"]),
            float(st_em["delta"]) * 100.0,
            float(l_r["input_tokens_delta_vs_cot_greedy_pct"]),
            float(l_r["total_tokens_delta_vs_cot_greedy_pct"]),
        ]
        for i, v in enumerate(vals):
            agg[i].append(v)
        out.append([
            f"{m} {l}",
            f"{vals[0]:.3f}",
            f"{vals[1]:.3f}",
            f"{vals[2]:.3f}",
            fmt_signed(vals[3], 3, st_g["significant"] == "True"),
            fmt_signed(vals[4], 3, st_l["significant"] == "True"),
            fmt_signed(vals[5], 1, st_em["significant"] == "True"),
            f"{vals[6]:+.1f}",
            f"{vals[7]:+.1f}",
        ])
    means = [float(np.mean(x)) for x in agg]
    out.append([
        "Mean",
        f"{means[0]:.3f}",
        f"{means[1]:.3f}",
        f"{means[2]:.3f}",
        fmt_signed(means[3], 3),
        fmt_signed(means[4], 3),
        fmt_signed(means[5], 1),
        f"{means[6]:+.1f}",
        f"{means[7]:+.1f}",
    ])
    return "Table 12: No-History EB Planning vs. RQ1 Best", fmt_md_table(headers, out)


def table_13() -> tuple[str, str]:
    by = {(r["model"], r["language"]): r for r in load_csv(RESULTS / "rq5_planning_retrieval_interaction.csv")}
    headers = [
        "Panel",
        "CoT Delta (Greedy)",
        "EB Delta (Greedy)",
        "I_Greedy (F1)",
        "I_Greedy (EM, pp)",
        "I_Learned (F1)",
        "I_Uv (F1)",
    ]
    out = []
    agg_greedy = [[] for _ in range(4)]
    agg_three = [[] for _ in range(2)]
    for m, l in PANELS:
        r = by[(m, l)]
        cot_d = float(r["tier1_greedy_delta_cot_f1"])
        eb_d = float(r["tier1_greedy_delta_eb_f1"])
        ig_f1 = float(r["tier1_greedy_interaction_f1"])
        ig_em = float(r["tier1_greedy_interaction_em_pp"])
        for i, v in enumerate([cot_d, eb_d, ig_f1, ig_em]):
            agg_greedy[i].append(v)

        il_raw = r["tier2_learned_interaction_f1"]
        io_raw = r["tier2_oracle_uv_interaction_f1"]
        if il_raw == "NA":
            il_str = "---"
            io_str = "---"
        else:
            il_v = float(il_raw)
            io_v = float(io_raw)
            agg_three[0].append(il_v)
            agg_three[1].append(io_v)
            il_str = fmt_signed(il_v, 3, r["tier2_learned_sig_holm"] == "True")
            io_str = fmt_signed(io_v, 3, r["tier2_oracle_uv_sig_holm"] == "True")

        out.append([
            f"{m} {l}",
            fmt_signed(cot_d, 3),
            fmt_signed(eb_d, 3),
            fmt_signed(ig_f1, 3, r["tier1_greedy_sig_holm"] == "True"),
            fmt_signed(ig_em, 1, float(r["tier1_greedy_em_p_holm"]) < 0.05),
            il_str,
            io_str,
        ])

    out.append([
        "Mean",
        fmt_signed(float(np.mean(agg_greedy[0])), 3),
        fmt_signed(float(np.mean(agg_greedy[1])), 3),
        fmt_signed(float(np.mean(agg_greedy[2])), 3),
        fmt_signed(float(np.mean(agg_greedy[3])), 1),
        fmt_signed(float(np.mean(agg_three[0])), 3),
        fmt_signed(float(np.mean(agg_three[1])), 3),
    ])
    return (
        "Table 13: Planning-Retrieval Interaction Across Greedy Decoding (8 Panels) and Three-Candidate Pools (6 Local)",
        fmt_md_table(headers, out),
    )


def table_14() -> tuple[str, str]:
    rows_raw = load_csv(RESULTS / "rq5_exact_match_gating.csv")
    eb_l = {(r["model"], r["language"]): r for r in rows_raw if r["stack"] == "EB+Learned"}
    eb_c = {(r["model"], r["language"]): r for r in rows_raw if r["stack"] == "EB+Consensus"}

    headers = [
        "Panel",
        "Triggered (%)",
        "EB+L F1",
        "EB+L EM (%)",
        "EB+L -BM25",
        "EB+L -None",
        "EB+L -Best",
        "Learned (Trig.) -None",
        "EB+C -BM25",
        "EB+C -None",
        "Saved Tokens (%)",
    ]
    out = []
    agg = [[] for _ in range(10)]
    for m, l in PANELS:
        rl = eb_l[(m, l)]
        rc = eb_c[(m, l)]
        vals = [
            float(rl["trigger_pct"]),
            float(rl["gated_f1"]),
            float(rl["gated_em_pct"]),
            float(rl["delta_vs_bm25_f1"]),
            float(rl["delta_vs_none_f1"]),
            float(rl["delta_vs_rq1_best_f1"]),
            float(rl["triggered_delta_vs_none_f1"]),
            float(rc["delta_vs_bm25_f1"]),
            float(rc["delta_vs_none_f1"]),
            float(rl["saved_total_tokens_pct"]),
        ]
        for i, v in enumerate(vals):
            agg[i].append(v)
        out.append([
            f"{m} {l}",
            f"{vals[0]:.1f}",
            f"{vals[1]:.3f}",
            f"{vals[2]:.1f}",
            fmt_signed(vals[3], 3, float(rl["p_holm_vs_bm25"]) < 0.05),
            fmt_signed(vals[4], 3, float(rl["p_holm_vs_none"]) < 0.05),
            fmt_signed(vals[5], 3, float(rl["p_holm_vs_rq1_best"]) < 0.05),
            fmt_signed(vals[6], 3, float(rl["triggered_p_holm"]) < 0.05),
            fmt_signed(vals[7], 3, float(rc["p_holm_vs_bm25"]) < 0.05),
            fmt_signed(vals[8], 3, float(rc["p_holm_vs_none"]) < 0.05),
            f"{vals[9]:.1f}",
        ])
    means = [float(np.mean(x)) for x in agg]
    out.append([
        "Mean",
        f"{means[0]:.1f}",
        f"{means[1]:.3f}",
        f"{means[2]:.1f}",
        fmt_signed(means[3], 3),
        fmt_signed(means[4], 3),
        fmt_signed(means[5], 3),
        fmt_signed(means[6], 3),
        fmt_signed(means[7], 3),
        fmt_signed(means[8], 3),
        f"{means[9]:.1f}",
    ])
    return "Table 14: Exact-Match Gating Under EB + Learned and EB + Consensus", fmt_md_table(headers, out)


def build_all_tables() -> dict[str, tuple[str, str]]:
    stats = load_stat_index()
    return {
        "1": table_1(),
        "3": table_rq1("Python", 3),
        "4": table_rq1("Java", 4),
        "5": table_5(),
        "7": table_7(stats),
        "8": table_8(),
        "9": table_9(),
        "10": table_10(stats),
        "11": table_11(stats),
        "12": table_12(stats),
        "13": table_13(),
        "14": table_14(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce empirical manuscript tables from packaged CSVs.")
    parser.add_argument(
        "--table",
        default="all",
        help="Table number to reproduce (1, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14, or 'all').",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=None,
        help="Optional directory to write individual Markdown tables (e.g., outputs/tables).",
    )
    args = parser.parse_args()

    tables = build_all_tables()
    selected = list(tables.keys()) if args.table == "all" else [args.table]
    for key in selected:
        if key not in tables:
            raise SystemExit(f"Unknown table '{key}'. Available empirical tables: {', '.join(tables.keys())}")

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    for key in selected:
        title, body = tables[key]
        rendered = f"## {title}\n\n{body}\n"
        print(rendered)
        if args.out_dir is not None:
            out_path = args.out_dir / f"table_{int(key):02d}.md"
            out_path.write_text(rendered, encoding="utf-8")

    if args.out_dir is not None:
        print(f"Wrote {len(selected)} table(s) to {args.out_dir}")


if __name__ == "__main__":
    main()
