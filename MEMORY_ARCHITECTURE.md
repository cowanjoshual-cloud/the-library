# The Library — Memory Architecture (v2)

## Vision
The Library IS the agent. Panels are hyper-specialized stateless workers; the Library owns
identity, memory, routing, and learning. Memory is not a cache — it is the living substrate.

## Design goals
1. Every prompt/run becomes an immutable episodic folio (ground-truth preserved).
2. Working memory is hotloaded for every prompt in a run.
3. The Librarian groups folios into memories (synthesized shorter outlines + pointers to raw).
4. Panels never see memory/system context — only distilled prompts from Prompt Optimizer.
5. Recycle through routing until the memory page is complete (multi-turn, multi-project).
6. Tiered, decay-aware, Hebbian, decision-theoretic, meta-adaptable.

## Tiered memory (MEMTIER-inspired)
- **L0 Working (hot)**: in-process list for current run; injected into every prompt synthesis.
- **L1 Episodic (warm)**: one folio per run/prompt, immutable, with LibraryStep records and
  panel outputs. Stored as Markdown+JSON. Hebbian graph node.
- **L2 Semantic/Knowledge (cool)**: consolidated master knowledge folios produced by Librarian
  from clustered L1 folios. Shorter outlines with pointers to raw L1 folios.
- **L3 Archived (cold)**: pruned low-activation nodes retained for forensic recall.

## Core mechanisms (combined from latest research)
- **Ground-truth preservation (MemMachine)**: raw folios are never mutated; synthesis only
  adds outline nodes with pointers back to L1 folios.
- **Hebbian graph (existing)**: edges reinforce on co-activation; decay by recency half-life;
  activation score = recency_decay * access_freq * edge_weight.
- **Layered reflective memory (Camyla)**: retain/compress knowledge at multiple granularities
  (raw → folio → outline → knowledge article → LoRA example).
- **Decision-theoretic eviction (Beyond Heuristics)**: eviction/consolidation decisions
  maximize expected future utility under token budget, not just LRU/recency.
- **Stratified layers (AnalogSAGE)**: separate working/episodic/semantic/procedural stores
  with distinct read/write policies.
- **Modular design space (MemEvolve/EvolveLab)**: encode/store/retrieve/manage as swappable
  modules so the architecture itself can meta-adapt later (evolution deferred).
- **Meta-evolution (MemEvolve)**: joint evolution of experiential knowledge AND memory
  architecture — reserved for the evolution phase.

## Folio lifecycle
1. Prompt arrives → Memory Panel hotloads into L0 (working).
2. Router routes to panels; each panel executes with distilled prompt (Prompt Optimizer).
3. Panel outputs return to Library → recorded as LibrarySteps in the folio.
4. Folio finalized (L1) with synthesized short outline + pointers to raw panel outputs.
5. Librarian (background/on-demand) clusters L1 folios → L2 knowledge articles + Hebbian edges.
6. High-quality folios → LoRA dataset (L3 procedural memory).

## Memory page completion
A "memory page" is considered complete when its folio has: prompt, panel outputs, synthesized
outline, topic tags, and (if applicable) consolidated knowledge pointer. The Library recycles
the run through routing until all required fields are populated — not a single input but a
conversation/project.

## Module interfaces (swappable)
- encode(folio) -> node
- store(node, tier)
- retrieve(query, tier, top_k) -> nodes
- manage(policy) -> eviction/consolidation decisions

## Status
Implemented: L0/L1 + Librarian consolidation + Hebbian graph + panels.
Next: decision-theoretic manage module, L2 outline synthesis in Memory Panel, L3 archive.