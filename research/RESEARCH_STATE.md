# Research State

This file is a lightweight index of durable, committed research evidence.

It is not a run log. Do not copy large artifacts, provider responses, or full calibration corpora here. Read those only when a concrete question requires them.

## Research / production boundary

- Research-only workflows, scripts, corpora, and evaluation logic do not authorize production changes.
- A research result must be supported by committed evidence or an explicitly cited run/artifact before it is treated as established.
- Negative findings and execution blocks are durable information; do not silently reinterpret them as model-quality failures.
- Reopening a completed research path requires new evidence or a new research question.

## Stage 5 — LLM S3 classification calibration

### Question

Can an isolated LLM classifier recover the preregistered S3 structure reliably enough to satisfy the frozen quality gates without leaking gold labels or coupling the experiment to production code?

### Committed evidence

Primary research inputs:

- `research/llm_s3/classification_prompt.txt`
- `research/llm_s3/validation_corpus.json`
- `research/llm_s3/validation_gold.json`

Research execution/evaluation:

- `scripts/calibrate_llm_s3.py`
- `.github/workflows/llm_s3_calibration.yml`
- `.github/workflows/llm_s3_groq_calibration.yml`
- `tests/test_llm_s3_calibration_surface.py`

### Frozen evaluation structure

PR #55, merged at commit `a6029a5b99c355f10ba4f5671da5a3cffaa31cb2`, established the isolated Stage 5 surface with:

- 124 primary scoring items;
- 30 paraphrase groups;
- 49 hard-negative pairs;
- 11 non-scoring ambiguity IDs;
- classifier jobs isolated from gold labels;
- evaluator isolated from provider credentials;
- no retry/repair/fallback inside the primary classification contract.

The evaluator measures joint/per-frame quality, MODEL_WAIT behavior, hard-negative collapse, paraphrase consistency, and unsafe incomplete-signature collisions.

### Execution-block semantics

PR #56, merged at commit `68061056053721748ec3c0ed1b64e506df2add22`, supersedes any interpretation of transport exhaustion as model quality.

The observed run shape recorded by that commit had:

- Groq: 116 of 124 provider interactions not complete;
- Gemini: 118 of 124 provider interactions not complete.

Those results are **EXECUTION BLOCKED / NOT SCORABLE**, not evidence of poor model accuracy.

The evaluator therefore separates:

- execution-blocking failures: provider interaction did not yield a meaningful model output;
- model-output failures: the provider answered but the model violated the frozen output contract.

If any primary item is execution-blocked, provider quality metrics are not scored.

### Groq-only execution surface

PR #64, merged at commit `16c42ff2c1f55690a4e31f8692bb146e79495224`, added a separate Groq-only Stage 5 workflow:

- manual `workflow_dispatch` only;
- repository-owner guard;
- `contents: read`;
- full frozen corpus;
- 16-second minimum request interval;
- no Gemini surface;
- no retry, fallback, repair, cache, publisher, Telegram, or production state surface.

This is an execution/calibration surface only. Its existence is not a production recommendation.

## Do not repeat / do not infer

- Do not quote the original low joint-accuracy numbers from the transport-exhausted multi-provider run as model-quality results; PR #56, merged at commit 68061056053721748ec3c0ed1b64e506df2add22, explicitly invalidates that interpretation.
- Do not alter frozen Stage 5 prompt/corpus/gold while claiming comparability with the preregistered calibration.
- Do not add provider retries, fallback, repair, or hidden pacing changes to a calibration run without treating that as a new research contract.
- Do not promote S3 research findings into production guards without a separate validated production stage.
- Do not infer the latest provider feasibility, quota, or final calibration verdict from this summary. Those are time-sensitive and must be re-read from the relevant workflow run/artifact or later committed evidence.

## Other committed offline surfaces (navigation, not new verdicts)

- **R3-A R2/R3:** [final-post contract](r3a_r2_final_post_contract.py) and
  [approved-card contract](r3a_r3_approved_card_contract.py) are isolated
  admission experiments, not publisher/source approval. See
  [R2 checks](../.github/workflows/r3a_r2_research_pr_checks.yml) and
  [R3 checks](../.github/workflows/r3a_r3_research_pr_checks.yml).
  Test keys and fixture signatures do not establish clinical authority.
- **SAFE03:** historical [R6-P](../docs/SAFE03_R6P_PRODUCTION_SEAMS.md) through
  [R6-T](../docs/SAFE03_R6T_OFFLINE_PUBLISHER_SEAM.md) seam contracts describe
  offline acceptance and stage-specific limitations, not live status. Read
  [R6-U](../docs/SAFE03_R6U_UNIFIED_DELIVERY_CONTRACT.md) and
  [R6-V](../docs/SAFE03_R6V_HANDOFF_CONTRACT.md) for the later handoff boundary.
  At the 2026-12-23 baseline, R6-T/U flags in
  [publisher](../src/publisher/run_publisher.py) and R6-U/V flags in
  [publication store](../src/services/publication_store.py) are hard False.
  [Offline checks](../.github/workflows/safe03_offline_pr_checks.yml) exist;
  fixture receipts do not prove Telegram delivery, real reviewer/source
  approval or distributed exactly-once behavior.
- **Historical source-admission audit:** [2026-10-27 inventory](../evidence/source_admission_20261027_historical_UNVERIFIED.json)
  explicitly marks frozen HTML and source-level clinical approval NOT_VERIFIED.
  Do not use this as a current source verdict, approval or reason to rerun an
  old experiment. Reopen only for a new question or new verifiable evidence.

## Adding research conclusions

If another completed study matters to future work, add a compact entry only after its evidence location and verdict are verified. Prefer:

- QUESTION
- METHOD
- RESULT
- VERDICT
- EVIDENCE LOCATION
- DO NOT REPEAT
- OPEN QUESTION

over chronological transcripts.
