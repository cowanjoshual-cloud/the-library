# 🏛️ The Library

> **An Agent Architecture Centered on an Open, Trackable Library of Memory and Decoupled Panels.**

---

The canonical source is [cowanjoshual-cloud/the-library on main](https://github.com/cowanjoshual-cloud/the-library/tree/main). Start new work from main. Keep personal sessions, memory stores and local document roots out of Git.

## 💡 The Philosophy & Vision

Traditional agent architectures dump the entire conversation history along with a huge array of tools (JSON schemas) directly into a single LLM prompt. This creates context clutter, hallucinations, fragile reasoning, high token costs, and opaque black-box execution.

**The Library flips this paradigm:**
1. **The Agent IS the Library**: Memory is not an opaque vector database or hidden cache. Instead, the agent is a living, open library of human-readable Markdown folios (`library/entries/*.md`).
2. **Every Step is Logged**: Not just input and output, but **every single step in between and how it functioned** is written into the active Markdown folio.
3. **Decoupled Panels (No Tool Dumps)**: Capabilities (web search, prompt optimization, model selection, code execution) are isolated into independent **Panels** that can be added and modified dynamically from within the agent program. The LLM never sees a massive tool dump.
4. **Stateful "Bounce Back and Forth" Coordination**: 
   - A user prompt arrives and goes to **The Library**.
   - The Library's goal is to **complete the Library Entry**.
   - The Library recalls relevant prior folios/nodes from memory and adds them to the entry.
   - The entry is dispatched to the **Prompt Router**.
   - The Router bounces the task to the **Prompt Optimizer Panel**, which isolates the exact targeted query (e.g., recognizing that while conversational preamble is good context, the downstream search panel only needs `"current price of bitcoin"`).
   - The Router bounces the optimized query to the **Search Panel**, which retrieves live data without the core LLM ever dealing with raw search tools.
   - The Search Panel returns the exact response:
     ```text
     Todays price of bitcoin **November 2, 2026** is $76,727.89
     ```
   - The Library synthesizes the entry, closes the folio, and saves the open Markdown document to disk.

---

## 🧠 Autonomous Router & Model Strategy (24GB VRAM Budget)

The Router is an autonomous reasoning coordinator:
- **No Hardcoded If/Else Trajectories**: At each bounce, the Router inspects the active `LibraryEntry`, reflects on what prior panels returned, decides the next panel and payload, and self-corrects if a panel fails.
- **VRAM Efficiency**: The Router runs on a lightweight model (`qwen3.5:2b`, occupying only **2.8 GB VRAM**). This leaves **>21 GB of your 24GB VRAM** completely free for heavier reasoning or synthesis models (e.g. 14B/27B) or parallel panel workers.
- **Why not `d3:4b`?**: `d3:4b` in Ollama is configured with a specialized classification/decision renderer (meant for single boolean questions like `--ask "Is this a refund?"`), whereas `qwen3.5:2b` or `lfm3:latest` (1.1 GB) handle structured JSON trajectory routing and reflection natively.

---

## 📂 Project Architecture

```
the-library/
├── main.py                 # Central orchestrator: 'TheLibrary' agent and interactive CLI
├── memory.py               # Durable JSON/Markdown folios and episodic graph memory
├── memory_ledger.py        # Provenance-linked typed memories and reversible lifecycle events
├── document_rag.py         # Incremental SQLite FTS5 / lexical source retrieval
├── soul.py                 # Dynamic identity and per-panel working state
├── router_dynamic.py       # Fresh stateless routing with write-before-read checkpoints
├── panels.py               # Memory, RAG, search, code, filesystem and system panels
├── gateway.py              # Open ToolGateway for host and external capabilities
├── session_manager.py      # Session management with JSON and Markdown transcript logs
├── model_registry.py       # Local GGUF and Ollama model capability discovery
├── test_suite.py           # Verification test suite (5 comprehensive suites)
└── library/
    ├── entries/            # Human-readable Markdown folios for every interaction
    └── sessions/           # Session indexes and conversation graphs
```

---

## 🎛️ Built-in Core Functional Panels

| Panel | Identifier | Capabilities | Description |
| :--- | :--- | :--- | :--- |
| **Prompt Optimizer** | `prompt_optimizer` | `prompt_optimization`, `context_distillation` | Isolates target queries and strips noisy conversational preambles. |
| **Search Panel** | `search_panel` | `web_search`, `crypto_price`, `live_data` | Fetches live market quotes and web facts via secure gateway. |
| **Memory & Document Library** | `memory` | `memory_recall`, `memory_evolve`, `document_search`, `document_sources` | Recalls folios and source-linked typed memories; proposes, confirms, supersedes, retracts, and learns from explicit task-linked feedback. |
| **Soul and Working Context** | `soul` | `identity_load`, `working_state` | Reloads identity and self-editing guidance and records location and next need. |
| **Code Runner** | `code_runner` | `code_execute`, `computation` | Executes Python through the open gateway. |
| **Workspace File System** | `file_manager` | `file_read`, `file_write`, `file_list` | Reads and modifies files through the open gateway. |
| **Web Deep Reader** | `web_reader` | `web_fetch_page`, `article_extraction` | Fetches full web pages, strips HTML, and extracts clean article text. |
| **Model Selection** | `model_selector` | `model_discovery`, `weight_verification` | Inspects and validates local Ollama and GGUF model weights. |

---

## ⚡ Quick Start

### 1. Run the Architecture Demonstration
```bash
git clone https://github.com/cowanjoshual-cloud/the-library.git
cd the-library
python3 main.py
```
This runs the full end-to-end demonstration:
- Ingests the Bitcoin research inquiry.
- Bounces through Router -> Prompt Optimizer -> Search Panel -> Library.
- Produces live Bitcoin price and current date.
- Dynamically registers a custom panel at runtime.
- Runs a multi-turn follow-up that recalls memory from the first folio.

### 2. Launch the Interactive REPL
```bash
python3 main.py --interactive
```
Commands in the REPL:
- `/panels`: List currently registered panels.
- `/entries`: List persisted markdown folios.
- `/help`: Show command help.
- `/quit`: Exit.

### 3. Run the Offline Test Suite
```bash
python3 -m pytest tests/ -q
```
Validates:
- Fresh single-message model calls through routing, optimization, memory and final synthesis with simulated responses
- Human-readable Markdown step verification
- Query-led episodic recall over source folios; legacy graph traversal is opt-in and experimental
- Dynamic runtime panel addition and modification

---

## 🌌 Access Model & Configuration

The Library is intentionally open. It can inspect and modify its own source, use the filesystem and shell through its panels, and access capabilities available to its host process. Normal operating-system permissions still determine what the account running The Library can reach.

The gateway and self-modifier are open by default. Project-only behavior is an explicit opt-in:

    # Open host access is the default
    python3 main.py

    # Optional project-only gateway and self-modifier behavior
    LIBRARY_OPEN_ACCESS=0 LIBRARY_ALLOW_OUTSIDE_PROJECT=0 python3 main.py

The GUI binds to 127.0.0.1:8765 by default. Set LIBRARY_GUI_HOST=0.0.0.0 only when you intend to expose it through your network and have arranged access controls.

Python and shell commands run with the host user's privileges. Their gateway switches inherit the current open access mode unless explicitly set. Open access can be switched off and back on at runtime. These controls do not isolate self-modifying code. Keep the unauthenticated GUI private.

### Memory and document sources

Every request opens and saves its JSON and Markdown folio before retrieval. Router decisions, Soul transitions, prompt preparation, dispatches, and panel results are checkpointed. Each transition uses the current folio state and retrieves evidence for its next task. The graph receives the completed folio once. Background maintenance refreshes changed files and compiles linked knowledge articles.

Project and Library data are persistent base sources. The Memory panel manages additional roots or one-off indexing:

- sources: list configured roots.
- add_source: add and immediately index a persistent directory.
- remove_source: stop tracking a non-base root and remove indexed content not covered by another active root.
- index_path: index a file or directory; set add_root=true to keep a directory watched.
- search_documents: search indexed documents with source paths and chunk references.
- answer: synthesize a response from episodic memory, typed memories, and document evidence with citations.
- memory_propose: create a candidate fact, preference, project state, decision, goal, or procedure. It must link to at least one source reference and stays out of normal recall until confirmed. An optional explicit `claim_key` groups claims that describe the same state slot. Procedures and derived claims can include `depends_on` claim IDs; when a source changes or is retracted, dependent claims move to `needs_review` and leave ordinary recall until a human or agent reconfirms or replaces them.
- memory_confirm: promote a candidate or restore a `needs_review` claim after its dependencies are active.
- memory_supersede: replace an active or `needs_review` claim while preserving its prior value and evidence for historical queries.
- memory_retract: remove a claim from normal recall while retaining its event history.
- memory_list / memory_search: inspect the typed ledger, including candidates when requested.
- memory_feedback: record an explicit helpful/unhelpful judgment linked to the task or folio that used the memory. Its smoothed utility score has only a small bounded effect on ranking.

Typed memory events are stored in library/memory_records.jsonl when records are created. Episodic folios remain the source record; typed memories are curated, provenance-linked views. A narrow capture path recognizes explicit commands such as “remember that …”, “remember this: …”, and “save this to memory: …” after the folio is persisted, then creates a source-linked candidate. Exact active/candidate duplicates are reused. The candidate is never promoted automatically; confirm it in the Memory panel before normal recall can use it. This intentionally avoids model-inferred personal facts and captures no ordinary statement without an explicit memory command. Operations append lifecycle events rather than deleting earlier claims. Active claims are included by MemoryPanel search and answer; candidate memories require explicit inclusion. Superseded claims can be searched with an as_of time through the ledger API. Claims sharing an explicit claim_key and overlapping validity windows cannot both be confirmed; update a slot by superseding its active claim. Explicit outcome feedback is retained with provenance; retrieval frequency alone does not count as evidence that a memory was useful. The task-level retrieval diagnostic is synthetic and does not measure model answer accuracy or task utility; see MEMORY_RESEARCH.md.

Additional roots are saved in library/document_sources.json. SQLite FTS5 is used when available, with a lexical fallback otherwise. Search results keep path and chunk provenance.

### Environment variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| LIBRARY_HOME | Repository directory | Select persistent home and runtime data location. |
| LIBRARY_GUI_HOST | 127.0.0.1 | GUI bind address. |
| LIBRARY_OPEN_ACCESS | 1 | Set to 0 to opt into project-only gateway behavior. |
| LIBRARY_ALLOW_OUTSIDE_PROJECT | 1 | Set to 0 to opt into project-only self-modification. |
| LIBRARY_ALLOW_CODE_EXECUTION | Inherit open access | Set to 0 to disable gateway Python execution or 1 to enable it. |
| LIBRARY_ALLOW_TERMINAL_EXECUTION | Inherit open access | Set to 0 to disable gateway shell execution or 1 to enable it. |
| LIBRARY_DOCUMENT_ROOTS | empty | Path-separated additional persistent document roots. |
| LIBRARY_RAG_MAX_FILE_BYTES | 8 MiB | Maximum source file size indexed by document RAG. |
| LIBRARY_OPENAI_COMPATIBLE_BASE_URL | unset | Opt in to an OpenAI-compatible API base such as `http://localhost:18435/v1`; unset keeps Ollama as the completion provider. |
| LIBRARY_OPENAI_COMPATIBLE_API_KEY | unset | Optional bearer credential for the configured provider; keep it in the process environment or secret manager, never in Git. |
| LIBRARY_OPENAI_COMPATIBLE_MODEL | unset | Optional explicit model ID; otherwise configured role IDs are matched against `/models`, then the first discovered model is used. |

The Soul panel reloads the Library identity and self-editing guide at every transition, while each model call receives only a compact location/task state and a few ranked evidence passages. The full codebase and guide are searchable without being dumped into every prompt.
---

## 📊 Offline Memory Diagnostics

These diagnostics make retrieval behavior visible without calling a model. They are small engineering checks, not general memory benchmarks.

```bash
# Task-level evidence, temporal-state, quarantine, abstention, and injection checks
python3 evals/agentic_memory_eval.py --top-k 5

# Paired stale-decision retrieval diagnostic
python3 decision_eval.py --top-k 5
```

The task-level report separates episode-source recall from typed-claim recall, stale-source exposure, candidate quarantine, and whether a query-specific evidence span reaches the prompt budget. It uses synthetic fixtures and does not measure model reasoning or task success.

```bash
# Title lookup diagnostic over saved folios
python3 retrieval_eval.py --limit 20 --top-k 5

# Paired current-vs-archived command retrieval
python3 decision_eval.py --top-k 1
python3 decision_eval.py --top-k 4
```

`retrieval_eval.py` measures title lookup only; it does not score answer correctness. `decision_eval.py` uses four synthetic counterfactual pairs and reports source rank, fact recovery, archived-command exposure, and an exact-command replay proxy. The proxy is not an LLM reasoning, command execution, or task-success score.

Observed on the P920 with the current code: for 8 variants, the current source ranked first in all cases at both top-k 1 and top-k 4. At top-k 4, the older source ranked second in all 8 cases; the replay proxy therefore flags every wider context as ambiguous. This is a useful stale-evidence signal, not evidence that a model would choose the old command. The fixture is deliberately small and cannot support broad performance claims; the P920 model gateway must be connected before model decision quality can be measured.

---

## 🤖 Model Endpoints

The `ToolGateway` defaults to Ollama `/api/chat` at `http://localhost:11434`. Set `LIBRARY_OPENAI_COMPATIBLE_BASE_URL` to opt into an OpenAI-compatible `/v1` provider; optional bearer credentials stay outside the repository. Model discovery and the GUI selector follow the configured provider. Set `LIBRARY_OPENAI_COMPATIBLE_MODEL` to pin one model across roles, or map provider model IDs in both `config/model_roles.json` and `config/panel_models.json`. The gateway will not silently substitute a different model when an explicit panel model ID is invalid.

| Endpoint | Port | Notes |
| :--- | :--- | :--- |
| Ollama | 11434 | Default `ToolGateway` completion provider; remains available when the optional provider is unset |
| llama.cpp server | 18435 | Host-specific OpenAI-compatible `/v1` example; opt in with `LIBRARY_OPENAI_COMPATIBLE_BASE_URL` |

Keep any API key outside the repository (environment variable or secret manager). The adapter does not reuse credentials from a separately running model service; configure the URL, optional key, and model in The Library process environment.

---

## 🧩 Adding and Modifying Panels at Runtime

Panels can be registered and configured dynamically from within the agent program:

```python
from main import TheLibrary
from panels import CustomPanel

lib = TheLibrary()

# 1. Define custom panel handler
def sentiment_analyzer(input_data, context=None):
    text = input_data.get("text", "")
    return {
        "origin": "sentiment_panel",
        "status": "success",
        "data": {"sentiment": "bullish", "confidence": 0.95},
        "functioning": f"Analyzed sentiment of {len(text)} characters."
    }

# 2. Register panel dynamically
panel = CustomPanel(
    panel_id="crypto_sentiment",
    name="Crypto Sentiment Analyzer",
    description="Analyzes market sentiment from headlines and social data.",
    capabilities=["sentiment_analysis"],
    handler=sentiment_analyzer
)
lib.add_panel(panel)

# 3. Modify panel at runtime
lib.modify_panel("crypto_sentiment", description="Updated description for high-frequency sentiment.")
```

---

## 📄 Structure of a Generated Library Folio

Each interaction creates an open Markdown document (e.g. `library/entries/entry_20261102_152228_hey_there_im_researching.md`):

1. **Folio Metadata Table**: Entry ID, Created At, Status, Session, Tags, and Linked Folios.
2. **Initial Inquiry & Entry Objective**: The raw user prompt and agent goal.
3. **Recalled Memory & Context Trails**: Prior folios retrieved by query; optional legacy graph exploration is labeled experimental.
4. **Execution Narrative: Step-by-Step Functioning**:
   - Every bounce and panel call with timestamps.
   - **How it Functioned**: Detailed explanation of the logic and transformations.
   - Structured JSON input and output.
5. **Final Synthesis & Resolution**: The completed resolution.
6. **Network & Graph Linkages**: Clickable links connecting this folio to related memory nodes.

---

## License

MIT License — see [LICENSE](LICENSE) for the full text.
