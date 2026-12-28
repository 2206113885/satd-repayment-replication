"""Static candidate selectors over three-candidate pools (Section 5.2 & Table 10).

Implements the four selectors compared in RQ3-RQ5:
  1. Consensus       : Step 1 validity check + pairwise directed-edit Jaccard consensus
  2. Filt+Consensus  : Step 1 + Step 2 non-comment edit filter + pairwise Jaccard consensus
  3. Ranker-only     : Step 1 + Step 3 pointwise GBDT ranker (without Step 2)
  4. Learned         : Step 1 + Step 2 + Step 3 pointwise GBDT ranker

All selectors break ties in slot order (`greedy < sample1 < sample2`) and fall
back to `greedy` when no candidate passes Step 1 syntactic validity.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib

from .features import edit_atoms, has_non_comment_edit, python_code_tokens

SLOT_ORDER = {"greedy": 0, "sample1": 1, "sample2": 2}
Row = Mapping[str, Any]


def _jaccard(a: frozenset, b: frozenset) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def _order_candidates(candidates: Sequence[Row]) -> list[Row]:
    if not candidates:
        raise ValueError("At least one candidate is required")
    return sorted(
        candidates,
        key=lambda c: (SLOT_ORDER.get(str(c["slot"]), 99), str(c["slot"])),
    )


def _step1_valid(ordered: Sequence[Row]) -> list[Row]:
    return [c for c in ordered if bool(c["valid"])]


def _step2_filter(
    before: str,
    valid_pool: Sequence[Row],
    language: str = "python",
    token_fn=python_code_tokens,
) -> list[Row]:
    substantive = [
        c
        for c in valid_pool
        if has_non_comment_edit(before, str(c["code"]), language=language, token_fn=token_fn)
    ]
    return substantive if substantive else list(valid_pool)


def _pairwise_consensus(
    before: str, pool: Sequence[Row], token_fn=python_code_tokens
) -> tuple[str, dict[str, float]]:
    if not pool:
        return "greedy", {}
    edits = {str(c["slot"]): edit_atoms(before, str(c["code"]), token_fn=token_fn) for c in pool}
    slots = [str(c["slot"]) for c in pool]
    if len(slots) == 1:
        return slots[0], {slots[0]: 0.0}
    scores = {
        s: sum(_jaccard(edits[s], edits[other]) for other in slots if other != s) / (len(slots) - 1)
        for s in slots
    }
    best = max(slots, key=lambda s: (scores[s], -SLOT_ORDER.get(s, 99)))
    return best, scores


def load_ranker(model_path: str | Path) -> dict[str, Any]:
    """Load a serialized scikit-learn ranker bundle from `models/`."""
    bundle = joblib.load(Path(model_path))
    if not isinstance(bundle, dict) or "estimator" not in bundle or "feature_names" not in bundle:
        raise ValueError(f"Invalid ranker bundle at {model_path}")
    return bundle


def _score_with_ranker(bundle: Mapping[str, Any], pool: Sequence[Row]) -> tuple[str, dict[str, float]]:
    if not pool:
        return "greedy", {}
    expected = set(bundle["feature_names"])
    feat_rows = []
    for c in pool:
        feats = {k: float(v) for k, v in c["features"].items() if k in expected}
        if set(feats.keys()) != expected:
            missing = sorted(expected - set(feats.keys()))
            raise ValueError(f"Missing ranker features for slot {c['slot']}: {missing}")
        feat_rows.append(feats)
    preds = bundle["estimator"].predict(feat_rows)
    scores = {}
    for c, pred in zip(pool, preds):
        val = float(pred)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite prediction for slot {c['slot']}")
        scores[str(c["slot"])] = val
    slots = [str(c["slot"]) for c in pool]
    best = max(slots, key=lambda s: (scores[s], -SLOT_ORDER.get(s, 99)))
    return best, scores


def select_consensus(
    before: str, candidates: Sequence[Row], token_fn=python_code_tokens
) -> tuple[str, dict[str, float]]:
    """Edit-based consensus over the Step 1 valid pool (retaining comment edits)."""
    ordered = _order_candidates(candidates)
    valid_pool = _step1_valid(ordered)
    if not valid_pool:
        return str(ordered[0]["slot"]), {}
    return _pairwise_consensus(before, valid_pool, token_fn=token_fn)


def select_filtered_consensus(
    before: str,
    candidates: Sequence[Row],
    language: str = "python",
    token_fn=python_code_tokens,
) -> tuple[str, dict[str, float]]:
    """Step 1 validity + Step 2 non-comment edit filter + pairwise edit Jaccard consensus."""
    ordered = _order_candidates(candidates)
    valid_pool = _step1_valid(ordered)
    if not valid_pool:
        return str(ordered[0]["slot"]), {}
    eligible = _step2_filter(before, valid_pool, language=language, token_fn=token_fn)
    return _pairwise_consensus(before, eligible, token_fn=token_fn)


def select_ranker_only(
    candidates: Sequence[Row], ranker_bundle: Mapping[str, Any]
) -> tuple[str, dict[str, float]]:
    """Step 1 validity + Step 3 pointwise GBDT ranker (without Step 2 filter)."""
    ordered = _order_candidates(candidates)
    valid_pool = _step1_valid(ordered)
    if not valid_pool:
        return str(ordered[0]["slot"]), {}
    return _score_with_ranker(ranker_bundle, valid_pool)


def select_learned(
    before: str,
    candidates: Sequence[Row],
    ranker_bundle: Mapping[str, Any],
    language: str = "python",
    token_fn=python_code_tokens,
) -> tuple[str, dict[str, float]]:
    """Three-step static selector: Step 1 validity + Step 2 filter + Step 3 GBDT ranker."""
    ordered = _order_candidates(candidates)
    valid_pool = _step1_valid(ordered)
    if not valid_pool:
        return str(ordered[0]["slot"]), {}
    eligible = _step2_filter(before, valid_pool, language=language, token_fn=token_fn)
    return _score_with_ranker(ranker_bundle, eligible)
