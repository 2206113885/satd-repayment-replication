"""Java parse-only frontend wrapper backed by JDK `javac`.

Locates `javac` and `java` via `JAVA_HOME` or `PATH` and compiles
`src/java/SatdJavaFrontend.java` and `src/java/JavaCandidateRecoveryProbe.java` on setup.
Uses the same feature and edit-atom definitions as Python (`src/features.py`).
"""

from __future__ import annotations

import atexit
import base64
import json
import os
import shutil
import subprocess
import tempfile
import threading
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

from .features import extract_candidate_features

JAVA_DIR = Path(__file__).resolve().parent / "java"
FRONTEND_SOURCE = JAVA_DIR / "SatdJavaFrontend.java"
RECOVERY_SOURCE = JAVA_DIR / "JavaCandidateRecoveryProbe.java"
EXPORTS = [
    f"--add-exports=jdk.compiler/com.sun.tools.javac.{pkg}=ALL-UNNAMED"
    for pkg in ("parser", "util")
]

_process: subprocess.Popen | None = None
_build_dir: Path | None = None
_java_bin: str | None = None
_lock = threading.Lock()


def _resolve_jdk_binaries(jdk_home: Path | None = None) -> tuple[str, str]:
    home = jdk_home or (Path(os.environ["JAVA_HOME"]) if os.environ.get("JAVA_HOME") else None)
    if home is not None:
        java_bin, javac_bin = home / "bin" / "java", home / "bin" / "javac"
        if java_bin.exists() and javac_bin.exists():
            return str(java_bin), str(javac_bin)
    java_path = shutil.which("java")
    javac_path = shutil.which("javac")
    if not java_path or not javac_path:
        raise RuntimeError(
            "JDK 21+ (`java` and `javac`) not found. Set JAVA_HOME or install a JDK on PATH."
        )
    return java_path, javac_path


def setup_java_frontend(build_dir: Path | None = None, jdk_home: Path | None = None) -> None:
    """Compile and start the persistent parse-only `javac` helper process."""
    global _process, _build_dir, _java_bin
    if _process is not None:
        return
    java_bin, javac_bin = _resolve_jdk_binaries(jdk_home)
    target_dir = Path(build_dir) if build_dir else Path(tempfile.mkdtemp(prefix="satd_java_"))
    target_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [javac_bin, *EXPORTS, "-d", str(target_dir), str(FRONTEND_SOURCE), str(RECOVERY_SOURCE)],
        check=True,
    )
    analyze_java.cache_clear()
    _build_dir = target_dir
    _java_bin = java_bin
    _process = subprocess.Popen(
        [java_bin, "-Xmx512m", *EXPORTS, "-cp", str(target_dir), "SatdJavaFrontend"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    atexit.register(close_java_frontend)


def close_java_frontend() -> None:
    global _process, _build_dir, _java_bin
    if _process is not None:
        if _process.stdin:
            _process.stdin.close()
        try:
            _process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _process.terminate()
            _process.wait(timeout=10)
        _process = None
        _build_dir = None
        _java_bin = None


def _recover_unmatched_delimiters(code: str, original_error: str) -> dict[str, Any]:
    if _build_dir is None or _java_bin is None:
        raise RuntimeError("Java frontend not initialized")
    proc = subprocess.run(
        [_java_bin, *EXPORTS, "-cp", str(_build_dir), "JavaCandidateRecoveryProbe"],
        input=code,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    lexical = json.loads(proc.stdout)
    tokens = lexical["tokens"]
    stack: list[str] = []
    mismatches = False
    pairs = {")": "(", "]": "[", "}": "{"}
    for kind, tok in tokens:
        if kind == "COMMENT":
            continue
        if tok in ("(", "[", "{"):
            stack.append(tok)
        elif tok in pairs:
            if not stack or stack[-1] != pairs[tok]:
                mismatches = True
            else:
                stack.pop()
    if not lexical["lexed"] or not (stack or mismatches):
        raise RuntimeError(f"Unresolved Java parser assertion: {original_error}")
    return {
        "parsed": False,
        "complete": False,
        "method_body": None,
        "contains_method": False,
        "nodes": {},
        "calls": [],
        "control": [],
        "names": [],
        "parse_errors": ["frontend_assertion", "unmatched_delimiters"],
        "lexed": True,
        "tokens": tokens,
    }


@lru_cache(maxsize=16384)
def analyze_java(code: str) -> dict[str, Any]:
    """Run parse-only `javac` analysis on a Java method snippet."""
    if _process is None or _process.stdin is None or _process.stdout is None:
        raise RuntimeError("Call setup_java_frontend() before analyzing Java code.")
    with _lock:
        if _process.poll() is not None:
            raise RuntimeError("Java frontend process exited unexpectedly.")
        _process.stdin.write(base64.b64encode(code.encode("utf-8")).decode("ascii") + "\n")
        _process.stdin.flush()
        line = _process.stdout.readline()
    if not line:
        raise RuntimeError("Java frontend returned empty output.")
    result = json.loads(line)
    if "frontend_error" in result:
        err = result["frontend_error"]
        if err == "java.lang.IllegalStateException: java.lang.AssertionError":
            return _recover_unmatched_delimiters(code, err)
        raise RuntimeError(err)
    return result


def java_structure(code: str) -> dict[str, Any]:
    r = analyze_java(code)
    return {
        **r,
        "nodes": Counter(r["nodes"]),
        "calls": set(r["calls"]),
        "control": set(r["control"]),
        "names": set(r["names"]),
    }


def java_code_tokens(code: str) -> tuple[tuple[Any, str], ...]:
    r = analyze_java(code)
    return tuple(tuple(t) for t in r["tokens"]) if r["lexed"] else tuple((-1, ch) for ch in code)


def java_validity_diagnostics(
    extracted_code: str,
    raw_output: str = "",
    finish_reason: str | None = None,
    output_tokens: int | None = None,
) -> dict[str, bool]:
    """Step 1 syntactic validity check for Java candidate methods."""
    code, raw = extracted_code or "", raw_output or ""
    r = analyze_java(code)
    tokens = [text for kind, text in r["tokens"] if kind != "COMMENT"]
    depth = 0
    balanced = True
    for tok in tokens:
        if tok == "{":
            depth += 1
        elif tok == "}":
            depth -= 1
        if depth < 0:
            balanced = False
    envelope = bool(
        tokens
        and "(" in tokens
        and ")" in tokens
        and tokens[-1] in ("}", ";")
        and balanced
        and depth == 0
        and r["lexed"]
    )
    complete = envelope and (raw.count("```") % 2 == 0)
    syntax = bool(r["parsed"]) and bool(code.strip())
    valid = complete and syntax and bool(r["contains_method"])
    return {
        "valid": valid,
        "syntax_valid": syntax,
        "complete_method": complete,
        "output_hit_limit": (finish_reason == "length") or (output_tokens == 2048),
    }


def extract_java_candidate_features(
    target_comment: str,
    target_before: str,
    candidate_code: str,
    flags: Mapping[str, Any],
    histories: Sequence[Mapping[str, Any]] = (),
    include_history_features: bool = True,
) -> dict[str, float]:
    """Extract the exact 33/30 static candidate features for Java methods."""
    return extract_candidate_features(
        target_comment=target_comment,
        target_before=target_before,
        candidate_code=candidate_code,
        flags=flags,
        histories=histories,
        include_history_features=include_history_features,
        struct_fn=java_structure,
        token_fn=java_code_tokens,
    )
