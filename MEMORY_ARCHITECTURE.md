# The Library — Memory Architecture

## Design intent

The Library is an open, self-modifying agent environment. Its identity, source, episodic records, compiled knowledge, and searchable documents form one working infrastructure. The P920 is the current host, not a permanent boundary on what the Library can become.

Project and Library data are persistent base knowledge. Other locations can be indexed for one request or added and removed as watched roots. The Library can inspect and change its own code and configuration through its panels. Open host access is the default; project-only gateway and self-modifier behavior is an explicit deployment choice.

## Memory layers

- **Working state:** current folio, last step, current panel, next need, and retrieved context. Soul reloads the versioned identity and self-editing guide each transition and writes a current snapshot plus a per-folio journal.
- **Episodic records:** every request is stored as an atomic JSON sidecar and readable Markdown folio. The folio is created before retrieval and updated after router decisions, prompt preparation, dispatches, panel results, and completion.
- **Associative memory:** the time-aware graph links episodic records and compiled nodes. Recall ranks evidence and follows weighted associations while preserving folio IDs.
- **Compiled knowledge:** the Librarian periodically synthesizes linked folios into reusable articles. It asks the configured model to distinguish records, inference, disagreement, and open questions; source folio references remain attached. A deterministic, source-rich article remains as a fallback.
- **Document retrieval:** an incremental SQLite index stores source paths, chunk ordinals, titles, and text. FTS5 is used when available, with a lexical fallback. Search results keep source provenance.

## Stateless model steps

Every model operation is a new session boundary and a fresh, single-turn request: one request message is constructed, no prior model transcript or session identifier is reused, and only the response plus saved state survives. Router reflection, prompt optimization, panel-level synthesis, final synthesis, and background knowledge compilation are separate calls. The application may retain a user's conversation history, but a model step never continues that history as an open model conversation.

Before each model step, The Library writes its current working state and reloads Soul for that room, then reads the state needed for the next action. The request gets a compact identity, current location, next need, a short summary of recent results, and only the best-matching memory and document evidence. The router limits recent step context; the optimizer builds a target-specific handoff from a few ranked passages. Background compilation carries forward a compact prior article plus a bounded batch of recent records. It does not attach the complete folio, full repository, or full guide to each model call. If the local model is unavailable, deterministic routing and panel fallbacks keep the Library usable.

## Request lifecycle and ordering

1. Open the folio and atomically save its Markdown and JSON snapshot.
2. Read relevant episodic graph records and document chunks.
3. Ask the router to select the next panel with a fresh single-turn model request, then write the routing decision.
4. Reload Soul at the next location, write its state, then retrieve relevant graph and document context for that transition.
5. Save the optimized prompt and panel dispatch before invoking the panel.
6. Save the panel result before the next router call reads memory.
7. Finalize the folio, update the user conversation session, and queue background source refresh and knowledge compilation.

The checkpoint callback follows **write, then read**: persist the in-progress folio, retrieve graph and document context for the next operation, then save the updated working-context snapshot. Soul runs before prompt optimization and again before the target panel when these are separate transitions.

## Recall and checkpoint behavior

Each new folio has a timestamp, a bounded prompt slug and a random suffix. The router saves JSON and Markdown snapshots during execution. It publishes the completed node to the graph once. A restart leaves unfinished Markdown folios on disk and skips them when discovering new graph nodes.

Location transitions query the next need. The graph and document index exclude the current folio before selecting evidence. Checkpoint and optimizer lookups do not train the graph. Reinforcing lookups strengthen only returned records after deduplication and limiting. The final evidence budget is 2,500 characters with up to three recalled snippets followed by worker results, newest first. Routing and identity records stay in the trace.

## Source management

The project and Library data are base document sources. The Memory panel supports persistent roots (sources, add_source, remove_source), one-off file or directory indexing (index_path), source-aware search (search_documents), and evidence synthesis (answer).

Extra roots are saved in library/document_sources.json. Removing a source deletes indexed rows only when no remaining root covers them. A file can be indexed once without adding its parent as a persistent root. Additional roots can also be configured with LIBRARY_DOCUMENT_ROOTS.

The index is a retrieval layer, not the authoritative record. Original files remain the evidence; folios and compiled knowledge articles preserve references. Unsupported, oversized, binary, or unreadable files may not yield searchable text.

## Open access and host boundary

Open gateway and self-modification behavior are enabled by default. The Library operates with the permissions of its host process and can use filesystem, shell, code, and other registered capabilities. Setting LIBRARY_OPEN_ACCESS=0 or LIBRARY_ALLOW_OUTSIDE_PROJECT=0 opts into project-only behavior; neither setting is the default.

## Recovery and evolution

Markdown folios and JSON snapshots provide human-readable and resumable records. Graph state and the SQLite index can be rebuilt from source files. Soul text and the self-editing guide are ordinary versioned files loaded at runtime, so edits apply on the next transition. Backups, compile checks, module reloads, and Git snapshots remain available through the self-modifier machinery.

Update this document, LIBRARIAN_SOUL.md, LIBRARIAN_SELF_GUIDE.md, tests, and source-management documentation together when behavior changes.