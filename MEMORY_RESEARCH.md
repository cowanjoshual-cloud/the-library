# Memory system research and design

## Why this exists

The Library should remember useful history without turning every old interaction into an equally authoritative fact. It also needs to show where a remembered claim came from, when it applied, whether it changed, and whether using it helped the task. This document separates published findings from the Library's current implementation and its proposed direction.

## Recent research reviewed

- **LLM Agent Memory: A Survey from a Unified Representation–Management Perspective** (AACL 2026, [ACL Anthology](https://aclanthology.org/2026.aacl-long.169/)). The survey separates the form of stored memory from the operations that construct, update, and query it. For The Library, this argues against treating “graph memory” as the whole architecture: raw episodes, curated claims, task procedures, and retrieval policies are separate design choices.
- **LEDGER: Auditable Agent Memory Under Change** (arXiv:2611.20927, 16 Nov 2026, [paper](https://arxiv.org/abs/2611.20927)). It makes provenance and validity intervals first-class, applies explicit update/conflict/deletion rules, and falls back to raw episodes when a claim store is incomplete. Its coding workload is synthetic; on LongMemEval the strongest reported differences fall within confidence intervals, so its design is more useful here than any headline score.
- **RAG in a Trenchcoat: When Minimal Memory Is Enough for Agentic Systems, and When It Isn't** (arXiv:2611.22179, 17 Nov 2026, [paper](https://arxiv.org/abs/2611.22179)). It reports that a minimal hybrid lexical/vector retriever with chronological notes can match more elaborate systems on some evaluated sets, while different memory forms trade off exact rule retrieval against transferring procedures. This is evidence to measure against a simple baseline before adding components, not a guarantee that one architecture wins every task.
- **DC-Bench: Does Agent Memory Keep What Decisions Depend On?** (arXiv:2612.01503, 1 Dec 2026, [paper](https://arxiv.org/abs/2612.01503)). It uses paired histories that differ in a decision-critical old fact and checks both recovery and the resulting decision. This exposes a gap in The Library's present title lookup diagnostic: finding a similarly titled folio does not show that the correct fact was found or used.
- **Multi-Granular Tree Memory: Preserving Temporal Locality for Long-Term Conversational Agents** (arXiv:2612.14626, 9 Dec 2026, [paper](https://arxiv.org/abs/2612.14626)). It groups adjacent, non-overlapping interaction blocks, keeps a parent summary with atomic child facts, and combines this local structure with hybrid retrieval. Its results support preserving episode context rather than creating broad all-to-all graph links; the reported benchmark results are still specific to its datasets and setup.

## What the current code actually does

1. Raw Markdown folios and JSON snapshots retain task traces. The folios are the evidence record.
2. `document_rag.py` indexes files in SQLite and uses FTS5 when available, with a lexical fallback.
3. `memory.py` builds a lightweight TF-IDF index over folios and a legacy weighted graph. The persisted graph contains dense, broad associations and is no longer traversed by ordinary recall. New broad tag-based graph links are disabled; explicit traversal of existing legacy edges remains experimental and may be noisy. Graph edges are not a fact store.
4. Ordinary episode recall is read-only. Ranking is based mainly on query match; access frequency and graph activation no longer make unrelated records appear relevant. A small recency tie-break remains, with a larger recency signal for explicitly temporal requests.
5. `memory_ledger.py` provides source-linked claims with candidate, active, superseded, and retracted states, temporal bounds, and explicit feedback. It is a manual curation path. A runtime ledger file is not present by default, and there is no automatic claim extraction or task-outcome learning loop yet.
6. `retrieval_eval.py` is a title lookup diagnostic over sampled folios. Its source-at-k and title-family indicators do not measure answer correctness, decision quality, or whether the memory caused an improvement. It must not be presented as a general memory benchmark.

## Proposed architecture

Keep one open Library and four distinct memory records, all traceable to original evidence:

| Record type | Stores | Update rule |
| --- | --- | --- |
| Episode | The user's request, observations, tool results, and outcome in a Markdown folio plus JSON snapshot | Current code checkpoints a folio in place during work; the target lifecycle is to treat a completed episode as evidence and add a new episode for later changes |
| Claim | A durable fact, preference, project state, decision, or goal with a source and valid-time interval | Propose from evidence; confirm, supersede, or retract explicitly; surface same-slot conflicts instead of guessing |
| Procedure | Conditions, steps, and observed outcomes for a reusable action | Promote only after repeated, independently evidenced success; keep failures and applicability bounds |
| Intention | A deferred action, trigger, deadline, and completion state | Keep open until completed, cancelled, or expired; query when a trigger is reached |

The first code step adds optional explicit `claim_key` slots to the typed ledger. Confirmation rejects a second active record with the same key and an overlapping validity interval; updating a value can go through supersession, which keeps the former value available for historical queries. No key is inferred automatically, so old ledger records remain compatible and arbitrary natural-language matches do not create false conflicts.

Retrieval should use an intent gate, then search only the relevant channels. Exact historical questions should prefer episodes; “what is current” questions should consult active claims and validity; “how did we do this” questions should use verified procedures; deadlines should query intentions. The result should be a small evidence bundle with source IDs and dates. If two active claims conflict or evidence is weak, the reader should disclose that and seek more evidence rather than silently pick one.

## Evaluation needed before claiming improvement

The current title diagnostic is insufficient. A project-grade evaluation should include paired cases where changing one historical fact changes the right answer or action, time updates and false stale premises, retraction/forget requests, repeated similar tasks with different outcomes, and procedural reuse with applicability changes. Measure retrieval evidence precision/recall separately from final answer or action accuracy. Compare at least no memory, recent-history replay, raw-folio retrieval, and typed-ledger retrieval under the same model and prompt. Include multiple seeds and token/latency cost; report uncertainty and failures, not only a best score.

On the inspected host, a separate model service is already using the GPU. The Library's completion gateway currently targets Ollama and does not connect to that active authenticated OpenAI-compatible endpoint. Do not run model-based evaluation until provider configuration is integrated; retrieval changes remain CPU-only. This work does not start another model or change GPU or host-access settings.

## Work sequence

1. Preserve folios as the source of truth and keep normal recall read-only.
2. Make episode scoring deterministic and query-led; remove accidental duplicate-index drift and title-based episode collapse.
3. Finish claim slots, validity checks, provenance review, and conflict handling.
4. Add explicit candidate extraction from completed folios only after it can quote source spans and identify uncertainty; do not auto-confirm guesses.
5. Build the paired temporal/counterfactual and procedure-use benchmark before adding embeddings, a richer graph, or learned memory policies.
6. Add procedure and intention records only when their extraction, lifecycle, and evaluation can be implemented end-to-end.
