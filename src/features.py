"""Candidate validity checks, directed token edit atoms, and static 33/30-feature extraction.

Matches the feature schema of the 16 trained scikit-learn rankers in `models/`
(Table 6 in the paper):
  - Target Grounding (10 features)
  - Candidate Validity & Structure (13 features)
  - Edit Scope & Alignment (7 features)
  - Optional Historical Alignment (3 features; omitted in 30-feature no-history rankers)
"""

from __future__ import annotations

import ast
import difflib
import io
import math
import re
import textwrap
import tokenize
from collections import Counter
from functools import lru_cache
from typing import Any, Iterable, Mapping, Sequence

CONTROL_NODES = frozenset(
    ("If", "For", "AsyncFor", "While", "Try", "TryStar", "With", "AsyncWith", "Match")
)

HISTORY_FEATURES: tuple[str, ...] = (
    "history_edit_overlap_max",
    "history_edit_overlap_mean",
    "history_k",
)

FEATURE_NAMES_33: tuple[str, ...] = (
    "candidate_complete",
    "candidate_nodes",
    "candidate_nonempty",
    "candidate_parse",
    "candidate_structure_similarity",
    "candidate_tokens",
    "comment_words",
    "complete_method",
    "complete_method_known",
    "edit_anchor_max",
    "edit_anchor_mean",
    "edit_anchor_min",
    "edit_atoms",
    "edit_comment_coverage",
    "edit_deletions",
    "edit_insertions",
    "history_edit_overlap_max",
    "history_edit_overlap_mean",
    "history_k",
    "output_hit_limit",
    "output_hit_limit_known",
    "syntax_valid",
    "syntax_valid_known",
    "target_calls",
    "target_chars",
    "target_complete",
    "target_control",
    "target_lines",
    "target_names",
    "target_nodes",
    "target_parse",
    "target_tokens",
    "valid",
)

FEATURE_NAMES_30: tuple[str, ...] = tuple(
    f for f in FEATURE_NAMES_33 if f not in HISTORY_FEATURES
)

Row = Mapping[str, Any]


def _words(value: str) -> set[str]:
    return set(re.findall(r"[a-z_][a-z_0-9]*", (value or "").lower()))


def _jaccard(first: set, second: set) -> float:
    union = first | second
    return len(first & second) / len(union) if union else 1.0


def _overlap(first: set, second: set) -> float:
    return len(first & second) / len(first) if first else 0.0


def _mean(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


@lru_cache(maxsize=8192)
def python_structure(code: str) -> dict[str, Any]:
    """Extract Python AST node counts, calls, control constructs, and identifiers."""
    try:
        tree = ast.parse(textwrap.dedent(code))
    except (SyntaxError, ValueError, RecursionError):
        return {
            "parsed": False,
            "nodes": Counter(),
            "calls": set(),
            "control": set(),
            "names": set(),
            "complete": False,
            "contains_function": False,
        }
    nodes = list(ast.walk(tree))
    return {
        "parsed": True,
        "nodes": Counter(type(node).__name__ for node in nodes),
        "calls": {
            ast.dump(node.func, include_attributes=False)
            for node in nodes
            if isinstance(node, ast.Call)
        },
        "control": {
            type(node).__name__ for node in nodes if type(node).__name__ in CONTROL_NODES
        },
        "names": {node.id for node in nodes if isinstance(node, ast.Name)}
        | {node.arg for node in nodes if isinstance(node, ast.arg)}
        | {node.attr for node in nodes if isinstance(node, ast.Attribute)},
        "complete": len(tree.body) == 1
        and isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)),
        "contains_function": any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in nodes
        ),
    }


def structure_similarity(first: str, second: str, struct_fn=python_structure) -> float:
    """0.40 node-multiset Jaccard + 0.25 calls + 0.20 control + 0.15 names."""
    left, right = struct_fn(first), struct_fn(second)
    if not left["parsed"] or not right["parsed"]:
        return 0.0
    intersection = sum((left["nodes"] & right["nodes"]).values())
    union = sum((left["nodes"] | right["nodes"]).values())
    sim = 0.4 * intersection / max(1, union)
    for weight, key in ((0.25, "calls"), (0.20, "control"), (0.15, "names")):
        sim += weight * (_jaccard(left[key], right[key]) if (left[key] or right[key]) else 0.0)
    return sim


@lru_cache(maxsize=8192)
def python_code_tokens(code: str) -> tuple[tuple[int, str], ...]:
    """Tokenize Python code preserving strings, comments, logical newlines, and indentation."""
    try:
        return tuple(
            (
                item.type,
                (
                    "\n"
                    if item.type == tokenize.NEWLINE
                    else (
                        item.string.expandtabs(8)
                        if item.type == tokenize.INDENT
                        else item.string
                    )
                ),
            )
            for item in tokenize.generate_tokens(io.StringIO(textwrap.dedent(code)).readline)
            if item.type not in (tokenize.ENCODING, tokenize.ENDMARKER, tokenize.NL)
        )
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return tuple((-1, ch) for ch in code)


def edit_atoms(before: str, after: str, token_fn=python_code_tokens) -> frozenset[tuple]:
    """Directed token edits anchored in original `before` token coordinates."""
    original, revised = token_fn(before), token_fn(after)
    atoms = set()
    matcher = difflib.SequenceMatcher(a=original, b=revised, autojunk=False)
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        if op in ("delete", "replace"):
            atoms.update(("delete", pos, *original[pos]) for pos in range(a0, a1))
        if op in ("insert", "replace"):
            atoms.update(
                ("insert", a0, a1, offset, *revised[pos])
                for offset, pos in enumerate(range(b0, b1))
            )
    return frozenset(atoms)


def has_non_comment_edit(
    before: str, after: str, language: str = "python", token_fn=None
) -> bool:
    """Step 2 non-comment edit filter: True iff at least one directed non-comment token edit exists."""
    lang = language.lower()
    if token_fn is None:
        token_fn = python_code_tokens
    atoms = edit_atoms(before, after, token_fn=token_fn)
    if not atoms:
        return False
    if lang == "python":
        ignored = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT}
        return any(atom[-2] not in ignored for atom in atoms)
    if lang == "java":
        return any(atom[-2] != "COMMENT" for atom in atoms)
    raise ValueError(f"Unsupported language: {language}")


def python_validity_diagnostics(
    extracted_code: str,
    raw_output: str = "",
    finish_reason: str | None = None,
    output_tokens: int | None = None,
) -> dict[str, bool]:
    """Step 1 syntactic validity check for Python candidate methods."""
    code = extracted_code or ""
    raw = raw_output or ""
    shape = python_structure(code)
    balanced_fences = raw.count("```") % 2 == 0
    nonempty = bool(code.strip())
    has_def = bool(re.search(r"^\s*(?:async\s+)?def\s+\w+\s*\(", code, re.M))
    syntax_valid = bool(shape["parsed"]) and nonempty
    complete_method = balanced_fences and has_def and bool(shape["contains_function"])
    valid = complete_method and syntax_valid
    hit_limit = (finish_reason == "length") or (output_tokens == 2048)
    return {
        "valid": valid,
        "syntax_valid": syntax_valid,
        "complete_method": complete_method,
        "output_hit_limit": hit_limit,
    }


def extract_candidate_features(
    target_comment: str,
    target_before: str,
    candidate_code: str,
    flags: Row,
    histories: Sequence[Row] = (),
    include_history_features: bool = True,
    struct_fn=python_structure,
    token_fn=python_code_tokens,
) -> dict[str, float]:
    """Extract the exact 33 (with history) or 30 (no-history) static candidate features."""
    if not isinstance(flags.get("valid"), bool):
        raise ValueError("flags['valid'] must be a boolean")

    t_shape = struct_fn(target_before)
    c_shape = struct_fn(candidate_code)
    t_tokens = token_fn(target_before)
    c_tokens = token_fn(candidate_code)
    edits = edit_atoms(target_before, candidate_code, token_fn=token_fn)
    changed_text = " ".join(str(atom[-1]) for atom in edits)
    anchors = [float(atom[1]) / max(1, len(t_tokens)) for atom in edits]

    features: dict[str, float] = {
        # Target Grounding (10)
        "target_chars": float(len(target_before)),
        "target_lines": float(len(target_before.splitlines())),
        "comment_words": float(len(_words(target_comment))),
        "target_tokens": float(len(t_tokens)),
        "target_parse": float(t_shape["parsed"]),
        "target_complete": float(t_shape["complete"]),
        "target_nodes": float(sum(t_shape["nodes"].values())),
        "target_calls": float(len(t_shape["calls"])),
        "target_control": float(len(t_shape["control"])),
        "target_names": float(len(t_shape["names"])),
        # Candidate Validity & Structure (13)
        "valid": float(flags["valid"]),
        "candidate_nonempty": float(bool(candidate_code.strip())),
        "candidate_parse": float(c_shape["parsed"]),
        "candidate_complete": float(c_shape["complete"]),
        "candidate_tokens": float(len(c_tokens)),
        "candidate_nodes": float(sum(c_shape["nodes"].values())),
        "candidate_structure_similarity": structure_similarity(
            target_before, candidate_code, struct_fn=struct_fn
        ),
        # Edit Scope & Alignment (7)
        "edit_atoms": float(len(edits)),
        "edit_insertions": float(sum(atom[0] == "insert" for atom in edits)),
        "edit_deletions": float(sum(atom[0] == "delete" for atom in edits)),
        "edit_anchor_mean": _mean(anchors),
        "edit_anchor_min": min(anchors, default=0.0),
        "edit_anchor_max": max(anchors, default=0.0),
        "edit_comment_coverage": _overlap(_words(target_comment), _words(changed_text)),
    }

    for name in ("syntax_valid", "complete_method", "output_hit_limit"):
        features[name] = float(bool(flags.get(name, False)))
        features[f"{name}_known"] = float(name in flags)

    if include_history_features:
        history_words = [
            _words(
                " ".join(
                    str(atom[-1])
                    for atom in edit_atoms(
                        str(h["code_before"]), str(h["code_after"]), token_fn=token_fn
                    )
                )
            )
            for h in histories
        ]
        changed_words = _words(changed_text)
        features["history_edit_overlap_mean"] = _mean(
            _jaccard(changed_words, hw) for hw in history_words
        )
        features["history_edit_overlap_max"] = max(
            (_jaccard(changed_words, hw) for hw in history_words), default=0.0
        )
        features["history_k"] = float(len(histories))

    for k, v in features.items():
        if not math.isfinite(v):
            raise ValueError(f"Non-finite feature value for {k}: {v}")
    return features
