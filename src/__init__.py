"""Core retrieval, feature extraction, static candidate selection, and statistical helpers.

Paper: On the Effectiveness of Retrieval-Augmented Self-Admitted Technical Debt Repayment
Authors: Yizheng He, Longlong Yu, Jidong Ge (Nanjing University), and Liguo Huang (Southern Methodist University)
"""

from .features import (
    FEATURE_NAMES_30,
    FEATURE_NAMES_33,
    HISTORY_FEATURES,
    edit_atoms,
    extract_candidate_features,
    has_non_comment_edit,
    python_validity_diagnostics,
)
from .metrics_and_stats import clustered_paired_bootstrap, holm_bonferroni_adjust
from .retrieval import (
    BM25Retriever,
    ExactMatchGate,
    build_view_text,
    fuse_rrf,
    normalize_comment,
    tokenize_code_text,
)
from .selector import (
    load_ranker,
    select_consensus,
    select_filtered_consensus,
    select_learned,
    select_ranker_only,
)

__all__ = [
    "BM25Retriever",
    "ExactMatchGate",
    "FEATURE_NAMES_30",
    "FEATURE_NAMES_33",
    "HISTORY_FEATURES",
    "build_view_text",
    "clustered_paired_bootstrap",
    "edit_atoms",
    "extract_candidate_features",
    "fuse_rrf",
    "has_non_comment_edit",
    "holm_bonferroni_adjust",
    "load_ranker",
    "normalize_comment",
    "python_validity_diagnostics",
    "select_consensus",
    "select_filtered_consensus",
    "select_learned",
    "select_ranker_only",
    "tokenize_code_text",
]
