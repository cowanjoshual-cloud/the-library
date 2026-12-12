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
5. `memory_ledger.py` provides source-linked claims with candidate, active, superseded, and retracted states, temporal bounds, and explicit feedback. `main.py` now captures only unambiguous user commands (“remember that …”, “remember this: …”, or “save this to memory: …”) as candidates linked to the completed folio; ordinary statements are not extracted, duplicate active/candidate text is reused, and promotion remains an explicit Memory-panel action. There is still no model-based extraction or task-outcome learning loop. A runtime ledger file is created only when a candidate or another ledger operation is written.
6. `retrieval_eval.py` is a title lookup diagnostic over sampled folios. Its source-at-k and title-family indicators do not measure answer correctness, decision quality, or whether the memory caused an improvement. It must not be presented as a general memory benchmark.

## Proposed architecture

Keep one open Library and four distinct memory records, all traceable to original evidence:

| Record type | Stores | Update rule |
| --- | --- | --- |
| Episode | The user's request, observations, tool results, and outcome in a Markdown folio plus JSON snapshot | Current code checkpoints a folio in place during work; the target lifecycle is to treat a completed episode as evidence and add a new episode for later changes |
| Claim | A durable fact, preference, project state, decision, or goal with a source and valid-time interval | Propose from evidence; confirm, supersede, or retract explicitly; surface same-slot conflicts instead of guessing |
| Procedure | Conditions, steps, and observed outcomes for a reusable action | Promote only after repeated, independently evidenced success; keep failures and applicability bounds |
| Intention | A deferred action, trigger, deadline, and completion state | Keep open until completed, cancelled, or expired; query when a trigger is reached |

Implemented: optional `claim_key` slots, ISO validity checks, and overlap-aware conflict rejection on confirmation. Updating a claim can go through supersession, which keeps the former value available for historical queries. No key is inferred automatically, so old ledger records remain compatible and arbitrary natural-language matches do not create false conflicts.

Retrieval should use an intent gate, then search only the relevant channels. Exact historical questions should prefer episodes; “what is current” questions should consult active claims and validity; “how did we do this” questions should use verified procedures; deadlines should query intentions. The result should be a small evidence bundle with source IDs and dates. If two active claims conflict or evidence is weak, the reader should disclose that and seek more evidence rather than silently pick one.

## Evaluation needed before claiming improvement

The current title diagnostic is insufficient. A small paired harness now lives in `decision_eval.py`, with fixtures in `evals/decision_pairs.json`. Each of four pairs keeps the query fixed, adds the same archived conflicting command to both arms, and changes only the current setup fact. It reports current-source rank, fact recovery, historical-source exposure, and an exact-command replay proxy. On this synthetic fixture, current source ranks first for all 8 variants at top-k 1 and 4. At top-k 4, the archived source ranks second for all 8; the command proxy marks all 8 contexts ambiguous. The top-k 1 score is 8/8 and the top-k 4 proxy is 0/8. These results demonstrate retrieval ordering and stale-context exposure on this fixture only. The proxy does not measure LLM reasoning or real action correctness, and four pairs cannot support general performance claims. A project-grade evaluation still needs annotated tasks for changed facts, temporal updates, false stale premises, retraction/forget requests, repeated similar tasks, and procedure applicability. Measure evidence precision/recall separately from model answer/action accuracy; compare no memory, recent-history replay, raw-folio retrieval, and typed-ledger retrieval under the same model and prompt, across multiple seeds with token/latency cost and uncertainty.

On the inspected P920, the host has two Xeon Gold 6148 CPUs (80 logical CPUs total), 128 GiB RAM, and an RTX 3090 with 24 GiB VRAM. The Library's folio TF-IDF and document SQLite/FTS retrieval are CPU and storage work; the existing retrieval path does not use GPU memory. A separate model service is already using the GPU. The completion gateway now has an opt-in OpenAI-compatible adapter with provider model discovery, but it does not inherit credentials from that separate process and no provider URL, key, or model has been configured in The Library. Model-backed evaluation remains pending that deployment configuration. Do not launch a second model for this work or change GPU, power, or host-access settings.

## Work sequence

1. **Implemented:** preserve folios as the source of truth and keep ordinary recall read-only.
2. **Implemented:** make episode scoring query-led; fix duplicate-index drift and stop collapsing similar dated episodes.
3. **Implemented:** add optional claim slots, temporal checks, provenance references, and conflict handling.
4. **Implemented:** recognize only explicit memory commands and create linked candidates after folio completion; no inferred extraction or automatic confirmation.
5. **Prototype complete:** create a small synthetic paired current-vs-archived retrieval diagnostic and add opt-in OpenAI-compatible gateway/model discovery. **Next:** configure The Library to use the already-running provider without storing credentials in Git, then grow the cases into a human-reviewed task set and score model decisions.
6. **Later:** add verified procedures and intentions with tested applicability, lifecycle, and outcomes.
