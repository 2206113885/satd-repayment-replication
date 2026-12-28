"""Retrieval views, BM25Okapi, Reciprocal Rank Fusion (RRF), and Exact-Match Gating.

Implements the exact retrieval formulations evaluated in RQ1 and RQ5:
- Symmetric retrieval views: `comment`, `code` (comments/docstrings stripped), and `combined`
- Code-aware tokenization with camelCase and snake_case splitting (full identifiers preserved)
- BM25Okapi (k1=1.5, b=0.75, epsilon=0.25) with strict cross-repository exclusion
- Equal-weight Reciprocal Rank Fusion (c=60, candidate depth=50)
- Exact-match comment gate (lowercased, whitespace-normalized verbatim match)
"""

from __future__ import annotations

import ast
import io
import math
import re
import textwrap
import tokenize
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

try:
    from rank_bm25 import BM25Okapi  # type: ignore[import-not-found]
except ImportError:
    class BM25Okapi:  # type: ignore[no-redef]
        """Exact pure-Python BM25Okapi fallback matching rank_bm25.BM25Okapi."""

        def __init__(
            self, corpus: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25
        ) -> None:
            self.k1, self.b, self.epsilon = k1, b, epsilon
            self.corpus_size = len(corpus)
            self.doc_freqs: list[Counter[str]] = []
            self.doc_len: list[int] = []
            nd: Counter[str] = Counter()
            for doc in corpus:
                self.doc_len.append(len(doc))
                freqs = Counter(doc)
                self.doc_freqs.append(freqs)
                for word in freqs:
                    nd[word] += 1
            self.avgdl = sum(self.doc_len) / max(1, self.corpus_size)
            idf_sum = 0.0
            neg_idfs: list[str] = []
            self.idf: dict[str, float] = {}
            for word, freq in nd.items():
                val = math.log(self.corpus_size - freq + 0.5) - math.log(freq + 0.5)
                self.idf[word] = val
                idf_sum += val
                if val < 0:
                    neg_idfs.append(word)
            avg_idf = idf_sum / max(1, len(self.idf))
            eps_val = epsilon * avg_idf
            for word in neg_idfs:
                self.idf[word] = eps_val

        def get_scores(self, query: Sequence[str]) -> list[float]:
            scores = [0.0] * self.corpus_size
            for q in query:
                idf = self.idf.get(q)
                if idf is None:
                    continue
                for i, freqs in enumerate(self.doc_freqs):
                    tf = freqs.get(q, 0)
                    if tf:
                        denom = tf + self.k1 * (1.0 - self.b + self.b * self.doc_len[i] / max(1e-12, self.avgdl))
                        scores[i] += idf * (tf * (self.k1 + 1.0) / denom)
            return scores

BM25_PARAMS = {"k1": 1.5, "b": 0.75, "epsilon": 0.25}
RRF_C = 60
RRF_DEPTH = 50

_TOKEN_RE = re.compile(
    r"[^\W\d]\w*|\d+(?:\.\d+)?|==|!=|<=|>=|->|=>|&&|\|\||\*\*|//|<<|>>|\+=|-=|\*=|/=|%=|[+\-*/%<>=!&|^~?:.]",
    re.UNICODE,
)
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def normalize_comment(comment: str) -> str:
    """Lowercase and collapse whitespace for verbatim exact-match gating."""
    return " ".join((comment or "").strip().lower().split())


def tokenize_code_text(text: str) -> list[str]:
    """Code-aware lexical tokenizer preserving full identifiers and sub-tokens."""
    if not isinstance(text, str):
        raise TypeError("Retrieval text must be a string")
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        token = match.group()
        tokens.append(token.lower())
        if token[0].isalpha() or token[0] == "_":
            parts = [
                part
                for chunk in token.split("_")
                if chunk
                for part in _CAMEL_RE.split(chunk)
                if part
            ]
            if len(parts) > 1:
                tokens.extend(part.lower() for part in parts)
    return tokens


def _mask_spans(source: str, spans: list[tuple[int, int]]) -> str:
    chars = list(source)
    for start, end in spans:
        for pos in range(start, end):
            if chars[pos] != "\n":
                chars[pos] = " "
    return "".join(chars)


def _line_offsets(source: str) -> list[int]:
    offsets = [0]
    for match in re.finditer("\n", source):
        offsets.append(match.end())
    return offsets


def _contains_comment_text(text: str, satd_comment: str) -> bool:
    needle = normalize_comment(satd_comment).strip("#/* \t")
    return bool(needle and needle in normalize_comment(text))


def strip_comments_python(source: str, satd_comment: str = "") -> str:
    """Strip comments, AST docstrings, and standalone SATD comment strings in Python."""
    offsets = _line_offsets(source)
    spans: list[tuple[int, int]] = []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return ""

    def pos(pair: tuple[int, int]) -> int:
        return offsets[pair[0] - 1] + pair[1]

    for tok in tokens:
        if tok.type == tokenize.COMMENT:
            spans.append((pos(tok.start), pos(tok.end)))

    try:
        tree = ast.parse(textwrap.dedent(source))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                body = node.body
                if (
                    body
                    and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)
                ):
                    lineno = body[0].lineno
                    for tok in tokens:
                        if tok.type == tokenize.STRING and tok.start[0] == lineno:
                            spans.append((pos(tok.start), pos(tok.end)))
                            break
    except SyntaxError:
        pass

    if satd_comment:
        meaningful = [
            t
            for t in tokens
            if t.type
            not in (tokenize.ENCODING, tokenize.COMMENT, tokenize.NL, tokenize.INDENT, tokenize.DEDENT)
        ]
        for idx, tok in enumerate(meaningful):
            if tok.type != tokenize.STRING or not _contains_comment_text(tok.string, satd_comment):
                continue
            prev_tok = meaningful[idx - 1] if idx else None
            next_tok = meaningful[idx + 1] if idx + 1 < len(meaningful) else None
            at_start = prev_tok is None or prev_tok.type == tokenize.NEWLINE or prev_tok.string in (":", ";")
            at_end = next_tok is None or next_tok.type in (tokenize.NEWLINE, tokenize.ENDMARKER) or next_tok.string == ";"
            if at_start and at_end:
                spans.append((pos(tok.start), pos(tok.end)))

    return _mask_spans(source, spans)


def strip_comments_java(source: str, satd_comment: str = "") -> str:
    """Strip line comments, block comments, and Javadocs in Java while preserving string literals."""
    spans: list[tuple[int, int]] = []
    strings: list[tuple[int, int, str]] = []
    i, length = 0, len(source)
    while i < length:
        if source.startswith("//", i):
            end = source.find("\n", i)
            end = length if end < 0 else end
            spans.append((i, end))
            i = end
        elif source.startswith("/*", i):
            end = source.find("*/", i + 2)
            if end < 0:
                return ""
            spans.append((i, end + 2))
            i = end + 2
        elif source.startswith('"""', i):
            start = i
            i += 3
            while i < length and not source.startswith('"""', i):
                i += 2 if source[i] == "\\" else 1
            if i >= length:
                return ""
            i += 3
            strings.append((start, i, source[start:i]))
        elif source[i] in ('"', "'"):
            quote = source[i]
            start = i
            i += 1
            while i < length and source[i] != quote:
                i += 2 if source[i] == "\\" else 1
            if i >= length:
                return ""
            i += 1
            strings.append((start, i, source[start:i]))
        else:
            i += 1

    if satd_comment:
        for start, end, val in strings:
            if not _contains_comment_text(val, satd_comment):
                continue
            left = source[:start].rstrip()
            right = source[end:].lstrip()
            if (not left or left[-1] in "{;}") and right.startswith(";"):
                spans.append((start, end))

    return _mask_spans(source, spans)


def build_view_text(view: str, language: str, satd_comment: str, code_before: str) -> str:
    """Construct symmetric retrieval view text (`comment`, `code`, or `combined`)."""
    lang = language.lower()
    if lang not in {"python", "java"}:
        raise ValueError(f"Unsupported language: {language}")
    if view == "comment":
        return satd_comment
    cleaned = (
        strip_comments_python(code_before, satd_comment)
        if lang == "python"
        else strip_comments_java(code_before, satd_comment)
    )
    if view == "code":
        return cleaned
    if view == "combined":
        return f"{satd_comment}\n{cleaned}"
    raise ValueError(f"Unsupported retrieval view: {view}")


@dataclass(frozen=True)
class CaseRecord:
    case_id: str
    repository: str
    language: str
    satd_comment: str
    code_before: str
    code_after: str


class BM25Retriever:
    """Cross-repository BM25Okapi retriever over a same-language historical case store."""

    def __init__(self, cases: Sequence[CaseRecord], view: str = "comment") -> None:
        self.view = view
        self.cases = list(cases)
        corpus = [
            tokenize_code_text(build_view_text(view, c.language, c.satd_comment, c.code_before))
            for c in self.cases
        ]
        self._engine = BM25Okapi(corpus, **BM25_PARAMS)

    def retrieve(
        self,
        satd_comment: str,
        code_before: str,
        language: str,
        exclude_repository: str | None = None,
        exclude_case_id: str | None = None,
        top_k: int = 3,
    ) -> list[dict]:
        query_text = build_view_text(self.view, language, satd_comment, code_before)
        scores = self._engine.get_scores(tokenize_code_text(query_text))
        ranked = []
        for idx, case in enumerate(self.cases):
            if exclude_repository and case.repository == exclude_repository:
                continue
            if exclude_case_id and case.case_id == exclude_case_id:
                continue
            ranked.append((float(scores[idx]), case.case_id, case))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [
            {"rank": rank, "case_id": cid, "score": score, "case": case}
            for rank, (score, cid, case) in enumerate(ranked[:top_k], 1)
        ]


def fuse_rrf(
    bm25_results: Sequence[Mapping[str, object]],
    dense_results: Sequence[Mapping[str, object]],
    c: int = RRF_C,
    depth: int = RRF_DEPTH,
) -> list[dict]:
    """Equal-weight Reciprocal Rank Fusion over Top-`depth` BM25 and Dense ranked lists."""
    bm25_ranks = {
        str(row["case_id"]): int(row.get("rank", idx))
        for idx, row in enumerate(bm25_results[:depth], 1)
    }
    dense_ranks = {
        str(row["case_id"]): int(row.get("rank", idx))
        for idx, row in enumerate(dense_results[:depth], 1)
    }
    fused = []
    for cid in bm25_ranks.keys() | dense_ranks.keys():
        br, dr = bm25_ranks.get(cid), dense_ranks.get(cid)
        score = (1.0 / (c + br) if br is not None else 0.0) + (1.0 / (c + dr) if dr is not None else 0.0)
        fused.append({"case_id": cid, "rrf_score": score, "bm25_rank": br, "dense_rank": dr})
    fused.sort(key=lambda item: (-item["rrf_score"], item["case_id"]))
    for idx, row in enumerate(fused, 1):
        row["rank"] = idx
    return fused


class ExactMatchGate:
    """Zero-parameter exact-match retrieval gate (Section 6.4).

    Invokes BM25/comment retrieval if and only if the target SATD comment matches
    a historical training comment verbatim after lowercasing and whitespace
    normalization; omits historical context otherwise.
    """

    def __init__(self, train_comments: Iterable[str]) -> None:
        self._index: frozenset[str] = frozenset(normalize_comment(c) for c in train_comments if c)

    def should_retrieve(self, target_comment: str) -> bool:
        return normalize_comment(target_comment) in self._index

    @property
    def unique_comment_count(self) -> int:
        return len(self._index)
