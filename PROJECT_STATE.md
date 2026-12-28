# Project State

Repository: `maximovavs/defectologist_bot`

Purpose: evidence-grounded automated content generation and publishing for the
speech-development channel, with strict source, quality, freshness, and safety
checks.

## Operating contract

Permission and action boundaries are defined in `AGENTS.md`.

This file grants no write, workflow-dispatch, provider, Telegram, or production
authorization.

## Last verified baseline

Read-only harness audit: 2026-12-23.

Observed live `main`: `ca3a35f19988d937a2ef457c37e9d84d6685299a`
(tree `05b841e586dc1102743a11c87857816fa3cefadd`; Verified signature).
Subject: `age_norms: exclusive CDC milestone reserve (2-15 months) (#142)`.

This snapshot is provenance only. Re-read live main, PRs, applicable protections
and workflow evidence before any authorized action.

## Project harness — on-demand navigation

Read this map at entry; follow only the links relevant to the task. This map
does not redefine editorial rules or executable contracts.

### Requirements (editorial and evidence)

| Question | Authority / implementation | Focused regression |
| --- | --- | --- |
| Audience, formats, scheduled rubrics, allowed source IDs | [rubrics](config/rubrics.yml), [sources](config/sources.yml), [topics](config/topics.yml) | [rubric quality](tests/test_rubric_quality.py), [topic policy](tests/test_topic_policy.py) |
| Source grounding, myth/fact, professional methods | [publisher: extraction, Tier-1 admission, routing](src/publisher/run_publisher.py); [generation and validation](src/services/llm_generator.py) | [grounding](tests/test_content_grounding.py), [myth fidelity](tests/test_myth_fact_fidelity.py), [method source routing](tests/test_method_piggybank_tier1_source_routing.py) |
| Age/evidence fidelity, hearing, diagnosis and oral safety | `llm_generator.py`: effective `_validate_output` chain and parent/pro validators | [age evidence](tests/test_parent_age_evidence_fidelity.py), [hearing](tests/test_parent_hearing_inference.py), [diagnostic role](tests/test_parent_diagnostic_role_boundary.py), [oral safety](tests/test_parent_oral_safety.py), [pro repair](tests/test_pro_friendly_repair.py) |
| Observable benefit, practical action, exercise coherence | `llm_generator.py`: benefit, structure, repair and coherence validators | [benefit](tests/test_parent_benefit_policy.py), [exercise coherence](tests/test_exercise_coherence_policy.py), [human text](tests/test_parent_human_text_quality.py) |

The source registry identifies eligible documents; it is not proof of clinical
approval or support for an individual claim. For an editorial question, use the
canonical source URL and exact supporting evidence, separate from generated text,
inference, and reviewer conclusions. Missing evidence is not permission to
invent a fact or relax a validator.

### Architecture (production paths)

| Concern | Path / actual contract | Focused regression |
| --- | --- | --- |
| Publisher and topic selection | [run_publisher.py](src/publisher/run_publisher.py), [topic_policy.py](src/services/topic_policy.py) | [topic policy](tests/test_topic_policy.py), [bounded evidence window](tests/test_bounded_topic_detection_window.py) |
| Freshness, dedup and provenance | [dedup_policy.py](src/publisher/dedup_policy.py), [publication_store.py](src/services/publication_store.py), publisher receipt and source/evidence handling | [editorial freshness](tests/test_editorial_freshness_policy.py), [myth claim freshness](tests/test_myth_fact_claim_freshness.py) |
| Visual prompt, roles/age/props, QA and bounded fallbacks | [visual_pipeline.py](src/services/visual_pipeline.py), visual prompt builders in `llm_generator.py` | [visual prompt](tests/test_visual_prompt_policy.py), [visual fallback](tests/test_visual_fallback_policy.py) |
| Reader Inbox (`question_week`): ingest, queue, evidence matching, answer closure | [reader_question_inbox.py](src/services/reader_question_inbox.py), [ingest workflow](.github/workflows/reader_inbox_ingest.yml), publisher + publication store | [inbox](tests/test_reader_question_inbox.py), [backlog](tests/test_reader_question_backlog.py) |
| Delivery safety, continuity, uncertain receipts/quarantine | [publication_store.py](src/services/publication_store.py), publisher sender/receipt, [state predecessor](scripts/resolve_production_state_predecessor.py) | [delivery state](tests/test_publication_delivery_state.py), [Telegram delivery](tests/test_telegram_visual_delivery.py) |

Reader Inbox uses a separate private cached queue, not a committed backlog; the
publisher reads it conditionally and records answered state in publication
history. Configuration and natural-run evidence must be verified separately;
do not load or reproduce reader payloads during startup.

### Tests and diagnostics

- Canonical [publisher policy PR checks](.github/workflows/publisher_policy_pr_checks.yml)
  define the Python 3.11 offline suite and its path filters. They are not an
  assertion that every file under `tests/` runs in every PR.
- [SAFE03 offline PR checks](.github/workflows/safe03_offline_pr_checks.yml) use
  [offline entrypoint](tools/safe03_r6p_ci_entrypoint.py) (includes selected
  visual/publisher regressions and blocks network access).
- Diagnostic ownership: [publisher reason attribution](tests/test_publisher_reason_attribution.py),
  [workflow contract](tests/test_workflow_contract.py), and the publisher's
  actual natural-run logs/receipts. Treat `Posted: 0` as a diagnostic outcome,
  not authorization to weaken a gate. Source probes are separate, potentially
  networked stages, never automatic startup tasks.

### Deploy / technical protections

- [Production workflow](.github/workflows/post.yml): scheduled/manual execution,
  state-scope isolation, exact predecessor-cache continuity before production.
  [Reader Inbox ingest](.github/workflows/reader_inbox_ingest.yml) is a separate
  gated workflow. File definitions do not prove live variable values.
- At the baseline, [Protected Main R1](https://github.com/maximovavs/defectologist_bot/rules/29061323)
  is active for main: signatures, PR-only squash, linear history, no deletion /
  non-fast-forward or bypass actors. It does not enforce required CI or
  approving reviews; verify applicable CI and user authorization independently.
- [AGENTS.md](AGENTS.md) governs exact-action authorization and fresh guards.
  Draft, Ready, merge and production actions are separate stages.

## Document status / research boundaries

- `AGENTS.md`: durable operating contract; this file: navigation and dated
  provenance, not a production log. `README.md` is legacy orientation only.
- [Research State](research/RESEARCH_STATE.md): committed research index,
  frozen inputs, offline contracts, negative findings and their limitations.
  Do not promote research/fixture approvals or historical unverified evidence
  into publication authority. SAFE03 remains hard OFF (R6-T/U/V seams);
  R3-A contracts remain offline-only. See the research index for exact pointers.
- `merged`, `CI-verified`, `natural-production-proven` and
  `delivery-confirmed` are distinct; a successful scheduled run is not proof
  of a published post.

## Current-state maintenance rule

Do not turn this file into a chronological log.

Keep here only durable production capabilities, canonical operating contracts,
stable source pointers, and a dated provenance baseline.

Do not store individual PRs, workflow runs, temporary failures, intermediate
RCA findings, or transient blockers here.

A merged change does not by itself prove natural-production behavior. Keep
`merged`, `CI-verified`, and `natural-production-proven` as distinct evidence
states.

Replace or remove current-state statements when a material merged change makes
them stale.

## Active work rule

Do not infer current blockers, open work, merge readiness, or production
validation from this file.

Establish those from fresh live GitHub state, relevant workflow evidence, and
the user's latest handoff.

## Next step

Establish the next concrete task from fresh GitHub state plus the user's current
handoff.

Default to read-only until a specific mutation or production stage is explicitly
authorized.
