"""
memory.py — The Library: Time-Aware Neural Memory Web
======================================================
This is the core of who the agent IS. The Library's identity, personality,
learned preferences, and knowledge of the world all live here.

Architecture:
  - Every interaction is an immutable episodic folio (Markdown + JSON)
  - Folios are nodes in a weighted graph with Hebbian edge reinforcement
  - Recency decay (configurable half-life) + access frequency = activation score
  - Graph state is persisted so Hebbian learning survives restarts
  - Pruning archives cold nodes; consolidation promotes hot clusters to Knowledge
  - Semantic fuzzy recall using TF-IDF style token weighting (no GPU required)
"""

from __future__ import annotations

import os
import uuid
import json
import math
import re
import datetime
import shutil
import threading
import functools
from collections import Counter
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Set, Tuple

from memory_ledger import MemoryLedger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _serialized_memory_method(func):
    """Serialize graph reads and writes; RLock permits nested persistence calls."""
    @functools.wraps(func)
    def wrapped(self, *args, **kwargs):
        with self.lock:
            return func(self, *args, **kwargs)
    return wrapped


def _now_iso() -> str:
    return datetime.datetime.now().isoformat()


def _parse_dt(value) -> datetime.datetime:
    """Safely coerce a value to datetime (string, datetime, or now)."""
    if isinstance(value, datetime.datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.datetime.fromisoformat(value)
        except ValueError:
            pass
    return datetime.datetime.now()


def _hours_ago(dt: datetime.datetime) -> float:
    """Returns fractional hours between now and dt (always >= 0)."""
    return max((datetime.datetime.now() - dt).total_seconds() / 3600.0, 0.0)


# ---------------------------------------------------------------------------
# LibraryStep — atomic execution record
# ---------------------------------------------------------------------------

class LibraryStep:
    """
    Represents one atomic execution step recorded inside a Library folio.
    Records not just what happened but HOW the panel functioned —
    making every decision permanently auditable and human-readable.
    """

    def __init__(
        self,
        step_index: int,
        panel_id: str,
        action: str,
        input_data: Any,
        functioning_explanation: str,
        output_data: Any,
        timestamp: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.step_index = step_index
        self.timestamp = timestamp or _now_iso()
        self.panel_id = panel_id
        self.action = action
        self.input_data = input_data
        self.functioning_explanation = functioning_explanation
        self.output_data = output_data
        self.metadata: Dict[str, Any] = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_index": self.step_index,
            "timestamp": self.timestamp,
            "panel_id": self.panel_id,
            "action": self.action,
            "input_data": self.input_data,
            "functioning_explanation": self.functioning_explanation,
            "output_data": self.output_data,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LibraryStep":
        return cls(
            step_index=d.get("step_index", 0),
            panel_id=d.get("panel_id", "unknown"),
            action=d.get("action", ""),
            input_data=d.get("input_data"),
            functioning_explanation=d.get("functioning_explanation", ""),
            output_data=d.get("output_data"),
            timestamp=d.get("timestamp"),
            metadata=d.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# LibraryEntry — a single open memory folio
# ---------------------------------------------------------------------------

class LibraryEntry:
    """
    A single, human-readable, trackable Memory Entry in The Library.

    Records every single step between user input and final synthesis,
    including HOW each panel functioned. Doubles as both the agent's
    working memory and an open, transparent Markdown document that any
    human (or future agent) can read.

    Stored as: library/entries/<entry_id>.md
    """

    def __init__(
        self,
        entry_id: str,
        user_prompt: str,
        session_id: str = "default",
        session_name: str = "MainSession",
        title: Optional[str] = None,
    ):
        self.id = entry_id
        self.session_id = session_id
        self.session_name = session_name
        self.created_at = _now_iso()
        self.completed_at: Optional[str] = None
        self.status = "in_progress"  # in_progress | completed | failed
        self.user_prompt = user_prompt
        self.title = title or self._generate_title(user_prompt)
        self.recalled_context: List[Dict[str, Any]] = []
        self.working_context: Dict[str, Any] = {}
        self.steps: List[LibraryStep] = []
        self.synthesis: Optional[str] = None
        self.links: List[str] = []
        self.tags: List[str] = []
        # Quality signal for LoRA extraction (0.0-1.0)
        self.quality_score: float = 0.0

    # -- Construction helpers -------------------------------------------------

    def _generate_title(self, prompt: str) -> str:
        clean = re.sub(r"[^a-zA-Z0-9\s]", "", prompt).strip()
        words = clean.split()
        if not words:
            return "Library Entry"
        return " ".join(words[:6]).title()

    # -- Mutation API ---------------------------------------------------------

    def add_recalled_context(self, context_items: List[Dict[str, Any]]):
        """Records memory nodes retrieved to inform this task."""
        self.recalled_context.extend(context_items)

    def add_step(
        self,
        panel_id: str,
        action: str,
        input_data: Any,
        functioning_explanation: str,
        output_data: Any,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> LibraryStep:
        """Records an intermediate execution step."""
        step = LibraryStep(
            step_index=len(self.steps) + 1,
            panel_id=panel_id,
            action=action,
            input_data=input_data,
            functioning_explanation=functioning_explanation,
            output_data=output_data,
            metadata=metadata,
        )
        self.steps.append(step)
        return step

    def complete(
        self,
        synthesis: str,
        links: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
    ):
        """Marks the entry complete and scores it for LoRA suitability."""
        self.status = "completed"
        self.completed_at = _now_iso()
        self.synthesis = synthesis
        if links:
            self.links = list(dict.fromkeys(self.links + [l for l in links if l not in self.links]))
        if tags:
            self.tags = list(dict.fromkeys(self.tags + [t for t in tags if t not in self.tags]))
        self.quality_score = self._compute_quality_score()

    def _compute_quality_score(self) -> float:
        """
        Heuristic quality score (0.0-1.0) indicating how valuable this folio
        is as a LoRA training example. Factors:
          - Has a substantive prompt (> 15 chars)             +0.2
          - Has a substantive synthesis (> 30 chars)          +0.3
          - Has 2+ execution steps logged                     +0.2
          - References recalled memory context                +0.1
          - Has explicit tags                                  +0.1
          - Synthesis references factual data ($, date, URL)  +0.1
        """
        score = 0.0
        if len(self.user_prompt) > 15:
            score += 0.2
        synth = self.synthesis or ""
        if len(synth) > 30:
            score += 0.3
        if len(self.steps) >= 2:
            score += 0.2
        if self.recalled_context:
            score += 0.1
        if self.tags:
            score += 0.1
        if re.search(r"(\$[\d,]+|\d{4}-\d{2}-\d{2}|https?://)", synth):
            score += 0.1
        return round(min(score, 1.0), 2)

    # -- Serialisation --------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "session_id": self.session_id,
            "session_name": self.session_name,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "status": self.status,
            "user_prompt": self.user_prompt,
            "recalled_context": self.recalled_context,
            "working_context": self.working_context,
            "steps": [s.to_dict() for s in self.steps],
            "synthesis": self.synthesis,
            "links": self.links,
            "tags": self.tags,
            "quality_score": self.quality_score,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LibraryEntry":
        e = cls(
            entry_id=d["id"],
            user_prompt=d.get("user_prompt", ""),
            session_id=d.get("session_id", "default"),
            session_name=d.get("session_name", "MainSession"),
            title=d.get("title"),
        )
        e.created_at = d.get("created_at", e.created_at)
        e.completed_at = d.get("completed_at")
        e.status = d.get("status", "in_progress")
        e.recalled_context = d.get("recalled_context", [])
        e.working_context = d.get("working_context", {})
        e.steps = [LibraryStep.from_dict(s) for s in d.get("steps", [])]
        e.synthesis = d.get("synthesis")
        e.links = d.get("links", [])
        e.tags = d.get("tags", [])
        e.quality_score = d.get("quality_score", 0.0)
        return e

    # -- Markdown rendering ---------------------------------------------------

    def to_markdown(self) -> str:
        """Renders the entire folio as clean GitHub-flavored Markdown."""
        created_dt = _parse_dt(self.created_at)
        try:
            fmt_date = created_dt.strftime("%B %-d, %Y %H:%M:%S")
        except ValueError:
            fmt_date = created_dt.strftime("%B %d, %Y %H:%M:%S")

        lines: List[str] = []

        lines.append(f"# Library Folio: {self.title}\n")
        lines.append("| Metadata | Record |")
        lines.append("| :--- | :--- |")
        lines.append(f"| **Entry ID** | `{self.id}` |")
        lines.append(f"| **Created At** | {fmt_date} |")
        if self.status == "completed":
            status_icon = "COMPLETED"
        elif self.status == "failed":
            status_icon = "FAILED"
        else:
            status_icon = "IN PROGRESS"
        lines.append(f"| **Status** | `{status_icon}` |")
        lines.append(f"| **Session** | {self.session_name} (`{self.session_id}`) |")
        lines.append(f"| **Quality Score** | `{self.quality_score:.2f}` / 1.00 |")
        tags_str = ", ".join(f"`{t}`" for t in self.tags) if self.tags else "*None*"
        lines.append(f"| **Tags** | {tags_str} |")
        if self.links:
            links_str = ", ".join(
                f"[{link}]({link}.md)"
                for link in self.links
            )
        else:
            links_str = "*None*"
        lines.append(f"| **Linked Folios** | {links_str} |")
        lines.append("\n---\n")

        # Section 1: User Request
        lines.append("## 1. Initial Inquiry and Entry Objective\n")
        lines.append(f"> **User Input:**\n> {self.user_prompt}\n")
        lines.append(
            "*The Library opened this entry to complete the above request. "
            "Every subsequent panel interaction and routing decision is recorded below.*"
        )
        lines.append("\n---\n")

        # Section 2: Recalled Memory
        lines.append("## 2. Recalled Memory and Context Trails\n")
        if self.recalled_context:
            lines.append(f"Recalled **{len(self.recalled_context)}** prior memory nodes/folios to inform this task:\n")
            for item in self.recalled_context:
                item_id = item.get("id", "Unknown")
                content = str(item.get("content", "")).strip()[:200]
                ctx = item.get("context", "General")
                score = item.get("recall_score", "")
                score_str = f" (score: {score:.2f})" if isinstance(score, float) else ""
                lines.append(f"- **Node {item_id}** `[{ctx}]`{score_str}: {content}")
        else:
            lines.append(
                "*No previous memory context was required or found for this interaction. "
                "A clean context trail was initiated.*"
            )
        lines.append("\n---\n")

        # Section 3: Execution Narrative
        lines.append("## 3. Execution Narrative: Step-by-Step Functioning\n")
        lines.append(
            "*This section details how the Library and its decoupled panels functioned "
            "sequentially without exposing full tools or context dumps to any single LLM.*\n"
        )
        for step in self.steps:
            lines.append(f"### Step {step.step_index}: `{step.panel_id}` Action: `{step.action}`\n")
            lines.append(f"- **Timestamp:** `{step.timestamp}`")
            lines.append(f"- **How It Functioned:**\n  > {step.functioning_explanation}\n")

            lines.append("- **Input Provided to Panel:**")
            if isinstance(step.input_data, (dict, list)):
                lines.append("```json")
                lines.append(json.dumps(step.input_data, indent=2, default=str))
                lines.append("```")
            else:
                lines.append(f"  `{str(step.input_data)[:300]}`")

            lines.append("- **Output Returned by Panel:**")
            if isinstance(step.output_data, (dict, list)):
                lines.append("```json")
                lines.append(json.dumps(step.output_data, indent=2, default=str))
                lines.append("```")
            else:
                lines.append(f"  `{str(step.output_data)[:300]}`")
            lines.append("")

        lines.append("---\n")

        # Section 4: Final Synthesis
        lines.append("## 4. Final Synthesis and Resolution\n")
        if self.synthesis:
            lines.append(f"{self.synthesis}\n")
        else:
            lines.append("*Entry still in progress. Final synthesis pending panel completion.*")
        lines.append("\n---\n")

        # Section 5: Memory Network Links
        lines.append("## 5. Network and Graph Linkages\n")
        lines.append(f"- **Entry File:** `library/entries/{self.id}.md`")
        lines.append(f"- **Session Archive:** `library/sessions/{self.session_name}/`")
        if self.links:
            lines.append("- **Direct Graph Edges:**")
            for link in self.links:
                lines.append(
                    f"  - Linked to folio: "
                    f"[{link}]({link}.md)"
                )
        else:
            lines.append("- *Entry stands as a primary root node in the current session graph.*")

        return "\n".join(lines)

    def save(self, base_dir: Optional[str] = None) -> str:
        """Atomically persist a readable folio and resumable JSON snapshot."""
        if base_dir is None:
            home = os.environ.get("LIBRARY_HOME") or os.path.dirname(os.path.abspath(__file__))
            base_dir = os.path.join(home, "library", "entries")
        os.makedirs(base_dir, exist_ok=True)
        md_path = os.path.join(base_dir, f"{self.id}.md")
        json_path = os.path.join(base_dir, f"{self.id}.json")
        for target, writer in (
            (json_path, lambda fh: json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2, default=str)),
            (md_path, lambda fh: fh.write(self.to_markdown())),
        ):
            tmp_path = target + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as fh:
                writer(fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
        return md_path

# ---------------------------------------------------------------------------
# TF-IDF Vocabulary — lightweight semantic scorer (no GPU)
# ---------------------------------------------------------------------------

class _TfIdfIndex:
    """
    Tiny in-memory TF-IDF index for fuzzy semantic recall without any
    embedding models. Lightweight enough to run on the CPU alongside
    heavy GPU models.
    """

    # Common English stopwords to ignore
    _STOP: Set[str] = {
        "the", "and", "for", "are", "was", "this", "that", "with", "from",
        "have", "has", "had", "not", "but", "what", "how", "its", "you",
        "your", "they", "their", "which", "when", "will", "been", "were",
        "into", "than", "then", "also", "each", "just", "can", "all",
        "any", "more", "some", "our", "about", "there", "would",
    }

    def __init__(self):
        # doc_id -> {token: tf}
        self._tf: Dict[str, Dict[str, float]] = {}
        # token -> doc count
        self._df: Counter = Counter()
        self._n_docs: int = 0

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        tokens = re.findall(r"\b[a-z][a-z0-9]{2,}\b|\b\d+\b", text.lower())
        return [t for t in tokens if t not in _TfIdfIndex._STOP]

    def index(self, doc_id: str, text: str):
        tokens = self._tokenize(text)
        if not tokens:
            return
        tf_raw = Counter(tokens)
        total = sum(tf_raw.values())
        self._tf[doc_id] = {t: c / total for t, c in tf_raw.items()}
        for t in set(tokens):
            self._df[t] += 1
        self._n_docs += 1

    def remove(self, doc_id: str):
        if doc_id not in self._tf:
            return
        for t in self._tf[doc_id]:
            self._df[t] = max(self._df[t] - 1, 0)
        del self._tf[doc_id]
        self._n_docs = max(self._n_docs - 1, 0)

    def score(self, doc_id: str, query_tokens: List[str]) -> float:
        if doc_id not in self._tf:
            return 0.0
        tf_map = self._tf[doc_id]
        n = max(self._n_docs, 1)
        total = 0.0
        for t in query_tokens:
            tf = tf_map.get(t, 0.0)
            df = self._df.get(t, 0)
            idf = math.log((n + 1) / (df + 1)) + 1.0  # smoothed IDF
            total += tf * idf
        return total


# ---------------------------------------------------------------------------
# TheLibraryMemory — the neural memory web
# ---------------------------------------------------------------------------

class TheLibraryMemory:
    """
    The Time-Aware Neural Memory Web -- the core identity of The Library agent.

    This is not just a database. It is a living, evolving graph that:
      - Retains every interaction as an immutable episodic folio
      - Decays old memories with exponential half-life (configurable)
      - Reinforces associations via Hebbian learning ("neurons that fire
        together, wire together") and *persists* those weights across restarts
      - Uses TF-IDF semantic similarity for fuzzy recall (no GPU required)
      - Prunes/archives cold nodes to keep the active graph lightweight
      - Promotes hot memory clusters to permanent Knowledge Folios

    Storage layout:
      library/
        entries/          <- episodic folios (one .md per interaction)
        knowledge/        <- consolidated master knowledge articles
        archive/          <- cold pruned folios (still readable, not active)
        graph_state.json  <- persisted Hebbian weights + node metadata
    """

    # Decay half-life in hours. Memories older than this feel "faded".
    # 48h = a thought from yesterday is at ~50% activation.
    HALF_LIFE_HOURS: float = 48.0

    # Activation cap (to prevent runaway reinforcement)
    MAX_ACTIVATION: float = 8.0

    # Hebbian edge weight bounds
    EDGE_WEIGHT_INIT: float = 0.5
    EDGE_WEIGHT_MAX: float = 4.0

    # Graph traversal: only follow co-activated edges at least this strong,
    # and cap fan-out so one seed cannot flood the context with neighbours.
    GRAPH_EDGE_MIN_WEIGHT: float = 1.0
    GRAPH_MAX_FANOUT: int = 5
    MAX_LINKS_PER_NODE: int = 12

    # Quality threshold for LoRA promotion eligibility
    KNOWLEDGE_QUALITY_THRESHOLD: float = 0.5

    # Hours dormant before pruning eligibility
    PRUNE_DORMANCY_HOURS: float = 720.0  # 30 days

    def __init__(
        self,
        storage_dir: Optional[str] = None,
        half_life_hours: float = 48.0,
    ):
        self.lock = threading.RLock()
        default_home = os.environ.get("LIBRARY_HOME") or os.path.dirname(os.path.abspath(__file__))
        self.storage_dir = os.path.abspath(storage_dir or os.path.join(default_home, "library"))
        self.entries_dir = os.path.join(self.storage_dir, "entries")
        self.knowledge_dir = os.path.join(self.storage_dir, "knowledge")
        self.archive_dir = os.path.join(self.storage_dir, "archive")
        self.graph_state_path = os.path.join(self.storage_dir, "graph_state.json")
        self.ledger = MemoryLedger(os.path.join(self.storage_dir, "memory_records.jsonl"))

        self.HALF_LIFE_HOURS = half_life_hours

        for d in (self.entries_dir, self.knowledge_dir, self.archive_dir):
            os.makedirs(d, exist_ok=True)

        # Neural graph: List of node dicts
        self.nodes: List[Dict[str, Any]] = []

        # Hebbian adjacency: (min_id, max_id) -> weight
        self.edge_weights: Dict[Tuple[int, int], float] = {}

        # Fast lookup: entry_id -> index in self.nodes
        self._id_to_node_idx: Dict[str, int] = {}

        # TF-IDF semantic index
        self._tfidf = _TfIdfIndex()

        # Live LibraryEntry objects (in-progress and recently completed)
        self.entries: Dict[str, LibraryEntry] = {}

        # Load persisted state first, then scan filesystem for new files
        self._load_graph_state()
        self._sync_filesystem()

    # -- Persistence ----------------------------------------------------------

    def _load_graph_state(self):
        """
        Loads persisted Hebbian weights and node metadata from graph_state.json.
        This is what gives the agent continuous memory across restarts.
        """
        if not os.path.exists(self.graph_state_path):
            return
        try:
            with open(self.graph_state_path, "r", encoding="utf-8") as f:
                state = json.load(f)

            for nd in state.get("nodes", []):
                nd["created_at"] = _parse_dt(nd.get("created_at"))
                nd["last_accessed_at"] = _parse_dt(nd.get("last_accessed_at"))
                self.nodes.append(nd)
                self._id_to_node_idx[nd["entry_id"]] = nd["id"]

            for edge in state.get("edges", []):
                pair: Tuple[int, int] = (int(edge[0]), int(edge[1]))
                self.edge_weights[pair] = float(edge[2])

            print(f" [Memory] Restored graph state: {len(self.nodes)} nodes, {len(self.edge_weights)} Hebbian edges.")
        except Exception as e:
            print(f" [Memory] Warning: Could not load graph state: {e}. Starting fresh.")
            self.nodes = []
            self.edge_weights = {}
            self._id_to_node_idx = {}

    @_serialized_memory_method
    def save_graph_state(self):
        """
        Persists the Hebbian weight matrix and node metadata to disk.
        Uses atomic write (.tmp then os.replace) to prevent corruption.
        """
        serialisable_nodes = []
        for nd in self.nodes:
            nd_copy = dict(nd)
            if isinstance(nd_copy.get("created_at"), datetime.datetime):
                nd_copy["created_at"] = nd_copy["created_at"].isoformat()
            if isinstance(nd_copy.get("last_accessed_at"), datetime.datetime):
                nd_copy["last_accessed_at"] = nd_copy["last_accessed_at"].isoformat()
            serialisable_nodes.append(nd_copy)

        state = {
            "saved_at": _now_iso(),
            "nodes": serialisable_nodes,
            "edges": [[a, b, w] for (a, b), w in self.edge_weights.items()],
        }
        tmp = None
        try:
            import tempfile
            parent_dir = os.path.dirname(self.graph_state_path)
            os.makedirs(parent_dir, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=parent_dir, prefix=".graph_state_", suffix=".tmp", delete=False
            ) as f:
                tmp = f.name
                json.dump(state, f, indent=2, default=str)
            os.replace(tmp, self.graph_state_path)
        except Exception:
            if tmp and os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except Exception:
                    pass
            raise

    @_serialized_memory_method
    def _sync_filesystem(self):
        """
        Scans entries/ and knowledge/ for any .md files not yet in the graph
        (e.g. files written by a previous session that crashed before saving state).
        """
        known_ids = {nd["entry_id"] for nd in self.nodes}
        now = datetime.datetime.now()

        for subdir, is_knowledge in [(self.entries_dir, False), (self.knowledge_dir, True)]:
            if not os.path.exists(subdir):
                continue
            for fname in sorted(os.listdir(subdir)):
                if not fname.endswith(".md"):
                    continue
                doc_id = fname[:-3]
                if doc_id in known_ids:
                    # Ensure TF-IDF is indexed for restored nodes
                    node_idx = self._id_to_node_idx.get(doc_id)
                    if node_idx is not None and node_idx < len(self.nodes):
                        self._tfidf.index(doc_id, self.nodes[node_idx].get("content", ""))
                    continue
                path = os.path.join(subdir, fname)
                self._index_file(path, doc_id, is_knowledge=is_knowledge, now=now)

    def _index_file(
        self,
        path: str,
        doc_id: str,
        is_knowledge: bool,
        now: datetime.datetime,
    ):
        """Parses a markdown document and registers it as a neural node."""
        try:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
        except Exception as e:
            print(f" [Memory] Warning indexing {path}: {e}")
            return

        if not is_knowledge and "| **Status** | `IN PROGRESS` |" in text.splitlines()[:10]:
            return  # Keep interrupted folios on disk for recovery only.

        node_id = len(self.nodes)
        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(path))

        # Extract tags
        tags: List[str] = []
        tags_match = re.search(r"\|\s*\*\*Tags\*\*\s*\|\s*(.*?)\s*\|", text)
        if tags_match:
            raw = tags_match.group(1)
            tags = [t.strip(" `") for t in raw.split(",") if t.strip(" `") and t.strip(" `") != "*None*"]

        # Extract title
        title_match = re.search(
            r"#\s*(?:Library Folio:|Master Knowledge Folio:)?\s*(.*?)\n", text
        )
        title = title_match.group(1).strip() if title_match else doc_id

        # Extract quality score if present
        qs_match = re.search(r"\*\*Quality Score\*\*\s*\|\s*`([\d.]+)`", text)
        quality_score = float(qs_match.group(1)) if qs_match else (0.8 if is_knowledge else 0.4)

        snippet = text[:500]

        node: Dict[str, Any] = {
            "id": node_id,
            "entry_id": doc_id,
            "title": title,
            "created_at": mtime,
            "last_accessed_at": mtime,
            "access_count": 1,
            "activation_strength": 1.5 if is_knowledge else 1.0,
            "is_knowledge": is_knowledge,
            "tags": tags,
            "content": snippet,
            "full_path": path,
            "context": "Master Knowledge Node" if is_knowledge else "Episodic Folio",
            "links": [],
            "quality_score": quality_score,
        }
        self.nodes.append(node)
        self._id_to_node_idx[doc_id] = node_id
        self._tfidf.index(doc_id, text)

    # -- Entry lifecycle ------------------------------------------------------

    @_serialized_memory_method
    def create_entry(
        self,
        user_prompt: str,
        session_id: str = "default",
        session_name: str = "MainSession",
        title: Optional[str] = None,
    ) -> LibraryEntry:
        """Instantiates a new open LibraryEntry."""
        now = datetime.datetime.now()
        ts = now.strftime("%Y%m%d_%H%M%S")
        slug_words = re.sub(r"[^a-zA-Z0-9\s]", "", user_prompt.lower()).split()[:4]
        slug = "_".join(slug_words) if slug_words else "entry"
        entry_id = f"entry_{ts}_{slug[:80]}_{uuid.uuid4().hex[:16]}"
        entry = LibraryEntry(
            entry_id=entry_id,
            user_prompt=user_prompt,
            session_id=session_id,
            session_name=session_name,
            title=title,
        )
        self.entries[entry_id] = entry
        return entry

    @_serialized_memory_method
    def save_entry(self, entry: LibraryEntry) -> str:
        """
        Persists the folio as Markdown, then registers or updates the neural node.
        Always saves graph state to disk after mutation.
        """
        path = entry.save(self.entries_dir)
        now = datetime.datetime.now()

        existing_idx = self._id_to_node_idx.get(entry.id)
        if existing_idx is not None and existing_idx < len(self.nodes):
            nd = self.nodes[existing_idx]
            nd["content"] = f"{entry.title}: {entry.user_prompt} -> {entry.synthesis or ''}"[:500]
            # Checkpoint writes are not retrievals.
            nd["full_path"] = path
            nd["tags"] = entry.tags
            nd["quality_score"] = entry.quality_score
        else:
            node_id = len(self.nodes)
            nd = {
                "id": node_id,
                "entry_id": entry.id,
                "title": entry.title,
                "created_at": now,
                "last_accessed_at": now,
                "access_count": 1,
                "activation_strength": 1.0,
                "is_knowledge": False,
                "tags": entry.tags,
                "content": f"{entry.title}: {entry.user_prompt} -> {entry.synthesis or ''}"[:500],
                "context": f"Session: {entry.session_name}",
                "links": [],
                "full_path": path,
                "quality_score": entry.quality_score,
            }
            self.nodes.append(nd)
            self._id_to_node_idx[entry.id] = node_id

        # Re-index for TF-IDF with full text
        self._tfidf.remove(entry.id)
        full_text = (
            f"{entry.user_prompt} {entry.synthesis or ''} {' '.join(entry.tags)} "
            + " ".join(step.functioning_explanation for step in entry.steps)
        )
        self._tfidf.index(entry.id, full_text)

        self.save_graph_state()
        return path

    @_serialized_memory_method
    def add_entry(self, content: str, context: str, links: Optional[List[int]] = None) -> int:
        """Legacy compatibility: adds a raw node without a Markdown folio."""
        node_id = len(self.nodes)
        now = datetime.datetime.now()
        doc_id = f"raw_{node_id}"
        nd: Dict[str, Any] = {
            "id": node_id,
            "entry_id": doc_id,
            "created_at": now,
            "last_accessed_at": now,
            "access_count": 1,
            "activation_strength": 1.0,
            "is_knowledge": False,
            "tags": [],
            "content": content[:500],
            "context": context,
            "links": links or [],
            "quality_score": 0.3,
        }
        self.nodes.append(nd)
        self._id_to_node_idx[doc_id] = node_id
        self._tfidf.index(doc_id, content)
        return node_id

    # -- Recall -- the agent's "thinking" -------------------------------------

    @staticmethod
    def _deduplicate(results: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
        """Drop near-duplicate folios, keeping the highest-scoring copy."""
        kept: List[Dict[str, Any]] = []
        signatures: List[Tuple[str, str]] = []
        for node in results:
            title = " ".join(
                re.sub(
                    r"[^a-z0-9]+",
                    " ",
                    (node.get("title") or node.get("entry_id") or "").lower(),
                ).split()
            )[:120]
            content = " ".join((node.get("content") or "").lower().split())[:300]
            duplicate = False
            for seen_title, seen_content in signatures:
                if (SequenceMatcher(None, title, seen_title).ratio() >= 0.9
                        or SequenceMatcher(None, content, seen_content).ratio() >= 0.9):
                    duplicate = True
                    break
            if not duplicate:
                kept.append(node)
                signatures.append((title, content))
                if len(kept) >= limit:
                    break
        return kept

    def _weighted_adjacency(self) -> Dict[int, List[Tuple[int, float]]]:
        """id -> [(neighbour_id, weight)] for edges above the traversal threshold."""
        adjacency: Dict[int, List[Tuple[int, float]]] = {}
        for (a, b), w in self.edge_weights.items():
            if w < self.GRAPH_EDGE_MIN_WEIGHT:
                continue
            adjacency.setdefault(a, []).append((b, w))
            adjacency.setdefault(b, []).append((a, w))
        for neighbours in adjacency.values():
            neighbours.sort(key=lambda x: x[1], reverse=True)
        return adjacency

    @_serialized_memory_method
    def recall(
        self,
        query: str,
        depth: int = 2,
        top_k: int = 5,
        min_score: float = 0.01,
        reinforce: bool = True,
        dedupe: bool = True,
        exclude_entry_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Time-Aware Semantic Neural Recall.

        Algorithm:
          1. Detect temporal intent modifiers in query
          2. Score every node with a composite function:
               TF-IDF semantic similarity      (primary signal, *3.0)
             + keyword exact match bonus        (fast path, *1.5)
             + recency decay  e^(-dt/tau)       (tau = half-life, *1.5)
             + log(1 + access_count) * 0.4     (frequency boost)
             + activation_strength              (Hebbian accumulated)
             + knowledge node bonus            (+1.5)
             + quality bonus                   (quality_score * 0.5)
             + temporal query bonus            (+2.0 if node < 3h old)
          3. Select top-k by composite score
          4. Traverse Hebbian graph edges via BFS to depth `depth`
          5. Apply Hebbian reinforcement to all activated nodes
          6. Persist updated graph state

        Returns list of node dicts, each annotated with `recall_score`.
        """
        now = datetime.datetime.now()
        q_lower = query.lower()

        temporal_keywords = {
            "earlier", "recently", "today", "just", "before",
            "past", "history", "trend", "yesterday", "last time",
        }
        is_temporal = bool(temporal_keywords.intersection(q_lower.split()))

        query_tokens = _TfIdfIndex._tokenize(query)

        scored: List[Tuple[float, Dict[str, Any]]] = []
        score_map: Dict[int, float] = {}

        for nd in self.nodes:
            doc_id = nd.get("entry_id", f"raw_{nd['id']}")
            if exclude_entry_id is not None and doc_id == exclude_entry_id:
                continue
            created_dt = _parse_dt(nd["created_at"])
            elapsed_h = _hours_ago(created_dt)

            # Semantic score
            semantic = self._tfidf.score(doc_id, query_tokens) * 3.0

            # Keyword exact-match bonus
            content_lower = nd["content"].lower()
            tags_text = " ".join(nd.get("tags", [])).lower()
            title_lower = nd.get("title", "").lower()
            keyword_hits = sum(
                1.0 for t in query_tokens
                if t in content_lower or t in tags_text or t in title_lower
            )
            keyword_bonus = keyword_hits * 1.5

            # Title match bonus: if query closely matches node title, boost significantly
            # Helps retrieval when query is the markdown title of the target entry
            node_title = nd.get("title", "").lower()
            if node_title and query_tokens:
                q_norm = " ".join(query_tokens)
                t_norm = " ".join(_TfIdfIndex._tokenize(node_title))
                if q_norm and t_norm:
                    from difflib import SequenceMatcher
                    title_sim = SequenceMatcher(None, q_norm, t_norm).ratio()
                    if title_sim >= 0.7:
                        keyword_bonus += 3.0 * title_sim  # up to +3.0 for close title match

            if semantic == 0.0 and keyword_bonus == 0.0 and not is_temporal:
                continue

            # Recency decay
            recency = math.exp(-elapsed_h / self.HALF_LIFE_HOURS) * 1.5

            # Frequency reinforcement
            freq_boost = math.log(1 + nd.get("access_count", 1)) * 0.4

            # Activation strength
            activation = nd.get("activation_strength", 1.0)

            # Knowledge node priority
            knowledge_bonus = 1.5 if nd.get("is_knowledge", False) else 0.0

            # Quality bonus
            quality_bonus = nd.get("quality_score", 0.0) * 0.5

            # Temporal recency bonus
            temporal_bonus = 2.0 if (is_temporal and elapsed_h < 3.0) else 0.0

            final_score = (
                semantic + keyword_bonus + recency + freq_boost
                + activation + knowledge_bonus + quality_bonus + temporal_bonus
            )

            if final_score >= min_score:
                scored.append((final_score, nd))
                score_map[nd["id"]] = final_score

        scored.sort(key=lambda x: x[0], reverse=True)
        seeds = [item[1] for item in scored[:top_k]]

        # BFS traversal over weighted Hebbian edges. Only edges at or above
        # GRAPH_EDGE_MIN_WEIGHT count as associations, and fan-out is capped so
        # one seed cannot flood the context with weak neighbours.
        adjacency = self._weighted_adjacency()

        results: List[Dict[str, Any]] = []
        visited: Set[int] = set()
        if exclude_entry_id in self._id_to_node_idx:
            visited.add(self._id_to_node_idx[exclude_entry_id])
        queue = list(seeds)
        current_depth = depth

        while queue and current_depth >= 0:
            next_queue: List[Dict[str, Any]] = []
            for node in queue:
                nid = node["id"]
                if nid in visited:
                    continue
                visited.add(nid)
                node_copy = dict(node)
                node_copy["recall_score"] = round(score_map.get(nid, 0.0), 3)
                results.append(node_copy)
                for other_id, _w in adjacency.get(nid, [])[: self.GRAPH_MAX_FANOUT]:
                    if other_id < len(self.nodes) and other_id not in visited:
                        next_queue.append(self.nodes[other_id])
            queue = next_queue
            current_depth -= 1

        # Reinforce only evidence actually returned to the caller.
        limit = top_k + depth
        results = self._deduplicate(results, limit) if dedupe else results[:limit]
        if reinforce and results:
            live_nodes = [self.nodes[r["id"]] for r in results if r["id"] < len(self.nodes)]
            self._hebbian_reinforcement(live_nodes, now)
            self.save_graph_state()

        return results

    # -- Hebbian learning -----------------------------------------------------

    def _hebbian_reinforcement(self, activated_nodes: List[Dict[str, Any]], now: datetime.datetime):
        """
        Neurons that fire together, wire together.
        Strengthens every pair of co-activated nodes.
        """
        node_ids = [nd["id"] for nd in activated_nodes]

        for nd in activated_nodes:
            nd["access_count"] = nd.get("access_count", 1) + 1
            nd["last_accessed_at"] = now
            nd["activation_strength"] = round(
                min(nd.get("activation_strength", 1.0) + 0.05, self.MAX_ACTIVATION), 3
            )

        for i in range(len(node_ids)):
            for j in range(i + 1, len(node_ids)):
                pair: Tuple[int, int] = (
                    min(node_ids[i], node_ids[j]),
                    max(node_ids[i], node_ids[j]),
                )
                current = self.edge_weights.get(pair, self.EDGE_WEIGHT_INIT)
                self.edge_weights[pair] = round(min(current + 0.1, self.EDGE_WEIGHT_MAX), 2)
                # Keep the explicit adjacency list in sync so the UI, stats and
                # external readers see the same graph the traversal uses.
                self._add_link(node_ids[i], node_ids[j])

    def _add_link(self, a_id: int, b_id: int) -> None:
        """Add a bidirectional link, capped so hubs cannot grow unbounded."""
        if a_id == b_id:
            return
        for src, dst in ((a_id, b_id), (b_id, a_id)):
            if src >= len(self.nodes) or dst >= len(self.nodes):
                continue
            links = self.nodes[src].setdefault("links", [])
            if dst not in links:
                links.append(dst)
            if len(links) > self.MAX_LINKS_PER_NODE:
                del links[: len(links) - self.MAX_LINKS_PER_NODE]

    # -- Memory maintenance ---------------------------------------------------

    def prune_cold_nodes(
        self,
        dormancy_threshold_hours: float = None,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """
        Archives episodic nodes that are:
          1. Dormant for longer than dormancy_threshold_hours
          2. Have activation_strength < 1.2 (not reinforced by Hebbian learning)

        Knowledge nodes are never pruned.
        Archived folios move to library/archive/ (still readable, just inactive).
        """
        threshold_h = dormancy_threshold_hours or self.PRUNE_DORMANCY_HOURS
        pruned = []
        kept = []

        for nd in self.nodes:
            if nd.get("is_knowledge", False):
                kept.append(nd)
                continue
            last_access = _parse_dt(nd.get("last_accessed_at", nd.get("created_at")))
            dormant_h = _hours_ago(last_access)
            activation = nd.get("activation_strength", 1.0)

            if dormant_h >= threshold_h and activation < 1.2:
                pruned.append(nd)
                if not dry_run:
                    self._archive_node(nd)
            else:
                kept.append(nd)

        if not dry_run and pruned:
            pruned_ids = {nd["id"] for nd in pruned}
            self.nodes = kept
            for i, nd in enumerate(self.nodes):
                nd["id"] = i
                self._id_to_node_idx[nd["entry_id"]] = i
            # Drop edges that reference pruned node IDs
            self.edge_weights = {
                (a, b): w
                for (a, b), w in self.edge_weights.items()
                if a not in pruned_ids and b not in pruned_ids
            }
            self.save_graph_state()

        return {
            "pruned_count": len(pruned),
            "kept_count": len(kept),
            "dry_run": dry_run,
            "pruned_entries": [nd.get("entry_id") for nd in pruned],
        }

    def _archive_node(self, nd: Dict[str, Any]):
        """Moves a cold folio to the archive directory."""
        src = nd.get("full_path", "")
        if src and os.path.exists(src):
            fname = os.path.basename(src)
            dst = os.path.join(self.archive_dir, fname)
            try:
                shutil.move(src, dst)
                nd["full_path"] = dst
                nd["context"] = "[ARCHIVED] " + nd.get("context", "")
            except Exception as e:
                print(f" [Memory] Warning archiving {src}: {e}")

    def link_nodes(self, entry_id_a: str, entry_id_b: str, weight: float = 1.0, save: bool = True):
        """
        Manually creates a bidirectional Hebbian edge between two nodes.
        Used by the Librarian when it discovers thematic connections during consolidation.
        """
        idx_a = self._id_to_node_idx.get(entry_id_a)
        idx_b = self._id_to_node_idx.get(entry_id_b)
        if idx_a is None or idx_b is None:
            return
        pair: Tuple[int, int] = (min(idx_a, idx_b), max(idx_a, idx_b))
        self.edge_weights[pair] = round(
            min(self.edge_weights.get(pair, 0.0) + weight, self.EDGE_WEIGHT_MAX), 2
        )
        nd_a = self.nodes[idx_a]
        nd_b = self.nodes[idx_b]
        if idx_b not in nd_a.get("links", []):
            nd_a.setdefault("links", []).append(idx_b)
        if idx_a not in nd_b.get("links", []):
            nd_b.setdefault("links", []).append(idx_a)
        if save:
            self.save_graph_state()

    def recall_for_injection(self, query: str, top_k: int = 2, max_snippet_len: int = 180,
                             exclude_entry_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Retrieves compact, high-signal memory snippets specifically formatted
        for injection into the Prompt Optimizer without overwhelming context.
        """
        recalled = self.recall(query=query, top_k=top_k, depth=0, reinforce=False,
                               exclude_entry_id=exclude_entry_id)
        snippets = []
        for node in recalled:
            entry_id = node.get("entry_id") or node.get("id", "unknown")
            text = node.get("content") or node.get("summary") or node.get("prompt") or ""
            clean_text = " ".join(str(text).split())
            if len(clean_text) > max_snippet_len:
                clean_text = clean_text[:max_snippet_len].rstrip() + "..."
            snippets.append({
                "entry_id": entry_id,
                "text": clean_text,
                "relevance": round(float(node.get("recall_score", 0.0)), 2)
            })
        return snippets

    # -- Diagnostics ----------------------------------------------------------

    def manage(self, token_budget: int = 4096) -> Dict[str, Any]:
        """Decision-theoretic memory management: evict/consolidate to maximize expected utility."""
        stats = self.get_time_aware_stats()
        pruned = self.prune_cold_nodes()
        # Consolidate if node count exceeds budget heuristic
        nodes = len(self.nodes) if hasattr(self, "nodes") else 0
        action = "prune" if nodes > token_budget // 32 else "hold"
        return {"pruned": pruned, "nodes": nodes, "action": action, "stats": stats}

    def get_time_aware_stats(self) -> Dict[str, Any]:
        """Comprehensive diagnostic metrics: temporal dynamics, edges, quality distribution."""
        knowledge_nodes = [nd for nd in self.nodes if nd.get("is_knowledge")]
        episodic_nodes = [nd for nd in self.nodes if not nd.get("is_knowledge")]

        activations = [nd.get("activation_strength", 1.0) for nd in self.nodes]
        avg_activation = round(sum(activations) / max(len(activations), 1), 3)

        qs_values = [nd.get("quality_score", 0.0) for nd in episodic_nodes]
        lora_eligible = sum(1 for q in qs_values if q >= self.KNOWLEDGE_QUALITY_THRESHOLD)

        id_to_entry = {nd["id"]: nd.get("entry_id", str(nd["id"])) for nd in self.nodes}
        top_edges = sorted(self.edge_weights.items(), key=lambda x: x[1], reverse=True)[:5]
        top_edges_readable = [
            {"edge": (id_to_entry.get(a, str(a)), id_to_entry.get(b, str(b))), "weight": w}
            for (a, b), w in top_edges
        ]

        cold = sum(
            1
            for nd in episodic_nodes
            if _hours_ago(_parse_dt(nd.get("last_accessed_at", nd.get("created_at"))))
            > self.PRUNE_DORMANCY_HOURS
            and nd.get("activation_strength", 1.0) < 1.2
        )

        archived = 0
        if os.path.exists(self.archive_dir):
            archived = len([f for f in os.listdir(self.archive_dir) if f.endswith(".md")])

        return {
            "total_nodes": len(self.nodes),
            "episodic_folios": len(episodic_nodes),
            "master_knowledge_nodes": len(knowledge_nodes),
            "archived_folios": archived,
            "reinforced_hebbian_edges": len(self.edge_weights),
            "top_hebbian_edges": top_edges_readable,
            "average_activation_strength": avg_activation,
            "lora_eligible_folios": lora_eligible,
            "cold_prune_candidates": cold,
            "half_life_hours": self.HALF_LIFE_HOURS,
        }

    def get_all_entries_summary(self) -> List[Dict[str, Any]]:
        """Returns a lightweight summary list for the UI memory inspector."""
        result = []
        for nd in self.nodes:
            created = nd["created_at"]
            accessed = nd["last_accessed_at"]
            result.append({
                "entry_id": nd.get("entry_id"),
                "title": nd.get("title", "Untitled"),
                "is_knowledge": nd.get("is_knowledge", False),
                "tags": nd.get("tags", []),
                "activation": round(nd.get("activation_strength", 1.0), 2),
                "quality_score": nd.get("quality_score", 0.0),
                "access_count": nd.get("access_count", 1),
                "created_at": created.isoformat() if isinstance(created, datetime.datetime) else str(created),
                "last_accessed_at": accessed.isoformat() if isinstance(accessed, datetime.datetime) else str(accessed),
                "path": nd.get("full_path", ""),
            })
        return result

    def get_graph_edges(self) -> List[Dict[str, Any]]:
        """Returns Hebbian edges in a format suitable for graph visualisation."""
        id_to_entry = {nd["id"]: nd.get("entry_id", str(nd["id"])) for nd in self.nodes}
        return [
            {
                "source": id_to_entry.get(a, str(a)),
                "target": id_to_entry.get(b, str(b)),
                "weight": w,
            }
            for (a, b), w in self.edge_weights.items()
        ]

    def export_markdown(self) -> str:
        """Exports the entire memory index as a readable Markdown document."""
        lines: List[str] = []
        lines.append("# The Library: Master Memory Index\n")
        lines.append(f"*Total Indexed Folios and Nodes: {len(self.nodes)}*\n")
        for nd in self.nodes:
            entry_ref = f" (`{nd.get('entry_id', 'raw')}`)" if "entry_id" in nd else ""
            badge = "[Knowledge]" if nd.get("is_knowledge") else "[Episodic]"
            lines.append(f"## {badge} Node {nd['id']}{entry_ref} - {nd.get('context', 'General')}\n")
            lines.append(f"- **Title:** {nd.get('title', 'Untitled')}")
            lines.append(
                f"- **Access Count:** `{nd.get('access_count', 1)}` | "
                f"**Activation:** `{round(nd.get('activation_strength', 1.0), 2)}`"
            )
            lines.append(f"- **Quality Score:** `{nd.get('quality_score', 0.0):.2f}`")
            lines.append(f"- **Content:** {nd['content'][:200]}\n")
        return "\n".join(lines)

    # -- Backwards compatibility alias (internal use in _load_existing_entries) -
    @_serialized_memory_method
    def _load_existing_entries(self):
        """Alias kept for Librarian compatibility: re-syncs filesystem."""
        self.nodes = []
        self.edge_weights = {}
        self._id_to_node_idx = {}
        self._tfidf = _TfIdfIndex()
        self._load_graph_state()
        self._sync_filesystem()


# Backwards compatibility alias
NeuralWeb = TheLibraryMemory
