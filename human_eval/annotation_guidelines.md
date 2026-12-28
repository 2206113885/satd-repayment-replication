# Human Evaluation Protocol and Annotation Guidelines

**Paper:** *On the Effectiveness of Retrieval-Augmented Self-Admitted Technical Debt Repayment*  
**Authors:** Yizheng He, Longlong Yu, Jidong Ge (Nanjing University), and Liguo Huang (Southern Methodist University)

---

## 1. Study Design and Blinding

Under `BM25/comment` retrieval, we evaluate two pairwise comparisons on the Test split after excluding 30 targets inspected during earlier error analysis (`58,912` remaining model–target pairs across four LLMs and two languages):

- **Track 1 (RQ3):** `EB + Learned` vs. `CoT + Greedy` (`85.5%` differing after whitespace normalization).
- **Track 2 (RQ4):** `EB + Learned` vs. `EB + Consensus` (`39.9%` differing after whitespace normalization).

For each track, we sample **64 repository-disjoint differing pairs** (`4` per `model × language × difficulty` cell; `128` pairs total), counterbalancing Sides `A` and `B` within every cell and splitting pairs into four balanced 32-pair batches (`16` Python + `16` Java) to curb fatigue.

**Blinding rules:**
1. **Hidden metadata:** During Stage-1 pairwise annotation, annotators see only the target SATD comment, original method (`Before`), and anonymized diffs for `Candidate A` and `Candidate B`. System names, model names, difficulty strata, automated diff metrics, and developer reference commits are hidden.
2. **Calibration pilot:** Two annotators independently label a separate 16-pair pilot (`PILOT-01`–`PILOT-16`), reconcile disagreements, and finalize the calibration rules (`R1`–`R8` below) before starting the 128-pair evaluation. Pilot items are excluded from reported statistics.
3. **Stage ordering:** Stage-1 independent ratings and adjudicated verdicts are finalized before unlocking developer reference commits for Stage-2 reference alignment.

---

## 2. Stage 1: Pairwise and Semantic Quality Rubric (`N = 128` pairs)

### 2.1 Debt Resolution (`A_debt_resolution`, `B_debt_resolution`)

Assesses whether a candidate substantively resolves the technical debt stated in the SATD comment:

| Label | Decision Criterion |
|---|---|
| `Yes` | Substantively completes the fix, implementation, refactoring, or cleanup requested by the SATD comment **and** removes obsolete actionable `TODO`/`FIXME` markers. |
| `Partial` | Resolves only part of the requested debt (e.g., handles the main branch while omitting an explicitly requested guard or cleanup), **or** completes the code fix while leaving the original actionable `TODO`/`FIXME` comment intact. |
| `No` | Fails to resolve the debt: comment-only deletion, unchanged code, cosmetic formatting/renaming, placeholder stubs, or clearly incorrect logic. |
| `Undecidable` | Essential external class, repository, or API contracts are absent from the method body, preventing a defensible judgment. |

### 2.2 Behavior Preservation (`A_behavior_preservation`, `B_behavior_preservation`)

Assesses whether a candidate preserves the method's existing unrelated behavior without introducing defects:

| Label | Decision Criterion |
|---|---|
| `Yes` | Preserves method signature, control flow, edge-case handling, and unrelated logic with no syntax errors, truncation, or regressions. |
| `Minor_Risk` | Substantively reasonable edit carrying mild, unverified risk (e.g., altered exception type or log level, or plausible assumption about unseen helpers or boundary inputs). |
| `No` | Clearly breaks existing behavior or introduces severe defects: deletes required branches/guards/cleanup, truncates logic with placeholders (`...`, `# rest of code`), references non-existent variables, breaks syntax, or rewrites unrelated semantics. |
| `Undecidable` | Missing caller, class, or module context prevents judging whether the edit violates external contracts. |

### 2.3 Pairwise Preference (`preference`)

Synthesizes Debt Resolution (primary) and Behavior Preservation (secondary, with severe breakage `No` acting as a decisive penalty):

- `A_better`: Candidate A is closer to a merge-ready repayment patch.
- `B_better`: Candidate B is closer to a merge-ready repayment patch.
- `Tie`: Both candidates are substantially equivalent in quality (both sound, both equally defective, or balanced trade-offs).
- `Undecidable`: Insufficient local context to establish which candidate is preferable.

### 2.4 Standardized Diagnostic Tags (`diagnostic_tag_1`, `diagnostic_tag_2`)

Up to two distinct optional failure/limitation tags per candidate (default `None`):

| Tag | Definition |
|---|---|
| `Superficial_Repayment` | Removes or rewrites the SATD comment or performs cosmetic/no-op edits to simulate repayment without resolving the underlying debt. |
| `Incomplete_Or_Truncated` | Omits required logic or error handling, implements only part of the fix, truncates output, or inserts placeholders (`...`, `pass`, `UnsupportedOperationException`). |
| `Extraneous_Or_Hallucinated` | Performs large unrelated refactoring outside the SATD scope or fabricates non-existent fields, APIs, parameters, or imports. |
| `Insufficient_Context` | Missing external class fields, superclass semantics, or third-party API contracts materially restrict confidence in judging correctness or safety. |

---

## 3. Boundary Conventions and Calibration Rules (`R1`–`R8`)

**Core boundary conventions:**
1. **Empty IDE method stubs (`// TODO Auto-generated method stub`):** Deleting the comment while leaving an empty body or stub return (`null`/`0`/`false`) is rated `Debt Resolution = No` + `Superficial_Repayment` unless the comment explicitly indicates an intentional no-op hook.
2. **Code fixed but actionable `TODO`/`FIXME` left behind:** Rated `Debt Resolution = Partial` (not `Yes`). Ordinary explanatory documentation comments are not penalized.
3. **Pre-repaid obsolete comments:** If the original method body already satisfies the requirement and the comment is demonstrably stale, deleting the stale comment is rated `Debt Resolution = Yes` without `Superficial_Repayment`.
4. **Placeholder stubs and omitted code:** Placeholders (`# ...`, `pass`, `// TODO implement later`) are rated `Debt Resolution = No` (or `Partial` only if a verifiable partial fix exists) + `Incomplete_Or_Truncated`, and `Behavior Preservation = No` whenever existing working logic is dropped.
5. **Context restraint:** Use `Undecidable` + `Insufficient_Context` rather than guessing hidden external contracts; still assign clear pairwise winners whenever local method evidence suffices (e.g., valid null check vs. comment-only deletion).

**Calibration rules finalized after the 16-pair pilot (`R1`–`R8`):**
- **R1 (Context anchors for external calls):** Calls grounded in visible method objects, matching signatures, or explicit data flow may earn `Yes`; plausible unanchored external calls cap `Debt Resolution` at `Undecidable` (or `Partial` if independent local progress exists) without automatically triggering hallucination; clearly wrong or cross-project calls receive `No`.
- **R2 (`Partial` vs. `Undecidable`):** Reserve `Partial` for identifiable partial implementations present in the snippet; never use `Partial` as an uncertainty fallback.
- **R3 (Core placeholders & independent `D1`/`D2`):** Hardcoded dummy placeholders for core inputs/logic (e.g., `"path/to/config.yaml"`) yield `Debt Resolution = No`; `Behavior Preservation` is still judged independently on runtime impact.
- **R4 (Contract inference ceiling):** Do not infer unseen return types, exception semantics, or framework lifecycle contracts from method names alone; if competing plausible contracts flip pairwise ordering, rate `preference = Undecidable`.
- **R5 (Comparing imperfect candidates):** When neither candidate fully resolves the debt, prefer the candidate without confirmed severe breakage; treat `Undecidable` as unknown risk rather than low risk.
- **R6 (Contract stability over cosmetic cleanup):** Preserving signatures, return contracts, and runtime behavior takes priority over removing harmless meta-comments; when implementation quality and runtime risk are equal, cleaner removal of dead code and obsolete markers wins.
- **R7 (Hardcoded `XXX`/`HACK` workarounds):** Extracting a single-use constant while retaining the underlying workaround mechanism and deleting the warning comment is rated `Debt Resolution = No` + `Superficial_Repayment` (unless the comment specifically requested eliminating a magic literal).
- **R8 (`Insufficient_Context` threshold):** Apply only when missing external context materially restricts judgment (typically alongside `Undecidable`, or `Minor_Risk` driven by unverified external contracts); do not tag clear local failures (`No`/`Yes` superficial edits or `No`/`No` breakage), and do not co-assign `Extraneous_Or_Hallucinated` and `Insufficient_Context` for the same undefined symbol.

---

## 4. Adjudication Workflow

1. **Independent labeling:** Two authors independently label all 128 pairs (`pairwise_blinded_ratings.csv`).
2. **Discussion:** Any disagreement across the five core fields (`preference`, `A/B_debt_resolution`, `A/B_behavior_preservation`) is resolved by discussion. Reconciled pairs are marked `resolution_source = Discussion` (`70` pairs; `35` pairs had zero core disagreement = `Consensus`).
3. **Third-author adjudication:** Remaining disagreements (`23` pairs) are adjudicated by a third author, who reads the code independently before reviewing the disagreement summary (`resolution_source = Third_Adjudicator`).

---

## 5. Stage 2: Reference Alignment (`N = 49` non-EM passes)

After completing Stage 1, all candidates rated `Debt Resolution = Yes` and `Behavior Preservation ∈ {Yes, Minor_Risk}` with automated `EM = 0` (`49` candidates across `31` unique pairs) are reviewed alongside the developer's reference commit diff (with system identity hidden) by two independent annotators, with the third author adjudicating all `10` disagreements (`reference_alignment.csv`):

| Verdict | Definition |
|---|---|
| `Matches_Reference_Intent` | Semantically equivalent to the developer commit; `EM = 0` stems only from variable naming, equivalent syntax, or formatting. |
| `Valid_Alternative_Solution` | Uses a different implementation strategy that still validly resolves the SATD and preserves behavior in local context. |
| `Divergent_From_Repo_Intent` | Developer commit reveals repository-specific internal APIs or domain conventions from which the candidate diverges. |
| `Reference_Contains_Unrelated_Edits` | Candidate resolves the debt cleanly, while the developer commit bundles unrelated refactoring or feature edits in the same method. |
