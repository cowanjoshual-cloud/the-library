"""
librarian.py — The Library: Background Librarian Engine
=========================================================
The Librarian is the agent's long-term memory curator. It runs in the
background (or on-demand) and does three things:

  1. CONSOLIDATION: Scans episodic folios, clusters them thematically,
     synthesizes permanent Master Knowledge Folios in library/knowledge/,
     and wires new Hebbian edges between related nodes.

  2. LORA PIPELINE: Extracts high-quality (score >= threshold) interaction
     pairs and distills them into:
       - ChatML JSONL  (for trl/unsloth SFTTrainer)
       - Alpaca JSON   (for llama.cpp finetune / general use)
       - LoRA config JSON
       - Ollama Modelfile
       - A ready-to-run unsloth training script (train_lora.py)

  3. HEALTH METRICS: Reports on memory density, decay state, LoRA
     eligibility, and recommended maintenance actions.

Architecture note:
  The Librarian is intentionally CPU-bound and lightweight. It reads
  Markdown files and writes JSON/JSONL. It never loads a model itself;
  the heavy lifting stays in the panels where GPU VRAM is managed.
"""

from __future__ import annotations

from model_defaults import default_model
import os
import json
import re
import datetime
import math
import queue
import threading
from typing import Any, Dict, List, Optional, Tuple

from gateway import ToolGateway


class TheLibrarian:
    """
    Background engine that transforms episodic memory folios into a
    time-aware, consolidated knowledge web and LoRA training datasets.
    """

    # Minimum quality score for a folio to enter the LoRA dataset
    LORA_QUALITY_THRESHOLD: float = 0.5

    # Minimum folios in a cluster to warrant a knowledge article
    MIN_CLUSTER_SIZE: int = 1

    def __init__(
        self,
        memory,
        gateway: Optional[ToolGateway] = None,
        base_dir: str = os.path.dirname(os.path.abspath(__file__)),
    ):
        self.memory = memory
        self.gateway = gateway or ToolGateway()
        self.base_dir = base_dir
        self.knowledge_dir = os.path.join(base_dir, "library", "knowledge")
        self.loras_dir = os.path.join(base_dir, "loras")
        self.datasets_dir = os.path.join(self.loras_dir, "datasets")
        self.weights_dir = os.path.join(self.loras_dir, "weights")

        for d in (self.knowledge_dir, self.datasets_dir, self.weights_dir):
            os.makedirs(d, exist_ok=True)

        self._maintenance_queue = queue.Queue(maxsize=1)
        self._maintenance_thread = None
        self._maintenance_lock = threading.RLock()
        self._maintenance_status = {"state": "stopped", "last_error": None, "last_completed_at": None}

    def start_background(self, document_rag=None):
        """Start one coalescing maintenance worker and queue the initial refresh."""
        with self._maintenance_lock:
            if self._maintenance_thread and self._maintenance_thread.is_alive():
                return
            def worker():
                self._maintenance_status["state"] = "idle"
                while True:
                    job = self._maintenance_queue.get()
                    try:
                        self._maintenance_status["state"] = "indexing"
                        rag = job.get("document_rag")
                        if rag:
                            self._maintenance_status["index_result"] = rag.refresh()
                        self._maintenance_status["state"] = "compiling"
                        self._maintenance_status["compile_result"] = self.consolidate_memory()
                        self._maintenance_status["last_error"] = None
                        self._maintenance_status["last_completed_at"] = datetime.datetime.now().isoformat()
                    except Exception as exc:
                        self._maintenance_status["last_error"] = str(exc)
                    finally:
                        self._maintenance_status["state"] = "idle"
                        self._maintenance_queue.task_done()
            self._maintenance_status["state"] = "starting"
            self._maintenance_thread = threading.Thread(target=worker, name="library-maintenance", daemon=True)
            self._maintenance_thread.start()
        self.schedule_maintenance(document_rag)

    def schedule_maintenance(self, document_rag=None):
        """Queue background indexing and compilation; coalesce if work is already queued."""
        try:
            self._maintenance_queue.put_nowait({"document_rag": document_rag})
            return {"queued": True}
        except queue.Full:
            return {"queued": False, "coalesced": True}

    def background_status(self):
        return dict(self._maintenance_status)

    # =========================================================================
    # 1. Thematic Knowledge Consolidation
    # =========================================================================

    def consolidate_memory(self, min_cluster_size: int = None) -> Dict[str, Any]:
        """
        Full consolidation pass:
          1. Load and parse all episodic folios
          2. Cluster by inferred domain tags
          3. Synthesize a Master Knowledge Folio per cluster
          4. Wire new Hebbian edges between related folios in the memory graph
          5. Update the master index
          6. Reload memory graph to include new knowledge articles
        """
        min_size = min_cluster_size or self.MIN_CLUSTER_SIZE
        print(" [Librarian] Initiating memory consolidation pass...")
        entries = self._load_all_folio_data()
        if not entries:
            return {"status": "no_entries", "message": "No folios found to consolidate."}

        # Cluster folios by primary inferred domain
        clusters: Dict[str, List[Dict[str, Any]]] = {}
        for entry in entries:
            tags = (
                entry.get("tags")
                or self._infer_tags(entry.get("user_prompt", "") + " " + entry.get("content", ""))
            )
            primary_tag = tags[0] if tags else "general_knowledge"
            clusters.setdefault(primary_tag, []).append(entry)

        synthesized_articles = []
        for tag, cluster_entries in clusters.items():
            if len(cluster_entries) >= min_size:
                article_path = self._synthesize_knowledge_article(tag, cluster_entries)
                synthesized_articles.append({
                    "topic": tag,
                    "folios_count": len(cluster_entries),
                    "path": article_path,
                })
                # Wire Hebbian edges between all folios in this cluster
                self._wire_cluster_edges(cluster_entries)

        master_index_path = self._update_master_index(entries, synthesized_articles)

        # Reload memory graph to include newly written knowledge articles
        if hasattr(self.memory, "_load_existing_entries"):
            self.memory._load_existing_entries()

        print(f" [Librarian] Consolidation complete: {len(synthesized_articles)} topic articles compiled.")
        return {
            "status": "success",
            "total_folios_analyzed": len(entries),
            "topics_synthesized": len(synthesized_articles),
            "articles": synthesized_articles,
            "master_index_path": master_index_path,
        }

    def _wire_cluster_edges(self, cluster_entries: List[Dict[str, Any]]):
        """
        Tells the memory graph to wire Hebbian edges between all folios in
        a thematic cluster. This means next time any one of these is recalled,
        the others get dragged along via BFS traversal.
        """
        if not hasattr(self.memory, "link_nodes"):
            return
        entry_ids = [e["id"] for e in cluster_entries]
        for i in range(len(entry_ids)):
            for j in range(i + 1, len(entry_ids)):
                self.memory.link_nodes(entry_ids[i], entry_ids[j], weight=0.5, save=False)
        if hasattr(self.memory, "save_graph_state"):
            self.memory.save_graph_state()

    def _load_all_folio_data(self) -> List[Dict[str, Any]]:
        """Parses all markdown folios in library/entries/."""
        entries_dir = os.path.join(self.base_dir, "library", "entries")
        if not os.path.exists(entries_dir):
            return []

        entries = []
        for fname in sorted(os.listdir(entries_dir)):
            if not fname.endswith(".md"):
                continue
            entry_id = fname[:-3]
            path = os.path.join(entries_dir, fname)
            try:
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()

                # Extract structured fields from Markdown
                user_prompt = ""
                synthesis = ""
                tags: List[str] = []
                quality_score: float = 0.0
                created_at = datetime.datetime.fromtimestamp(os.path.getmtime(path)).isoformat()

                # User prompt
                prompt_match = re.search(
                    r"## 1\..+?Initial Inquiry.*?\n+> \*\*User Input:\*\*\s*\n?> (.*?)\n\n",
                    text, re.DOTALL
                )
                if prompt_match:
                    user_prompt = prompt_match.group(1).strip()

                # Final synthesis
                synth_match = re.search(
                    r"## 4\..+?Final Synthesis.*?\n+(.*?)\n\n---",
                    text, re.DOTALL
                )
                if synth_match:
                    synthesis = synth_match.group(1).strip()
                    # Strip markdown italics on "in progress" placeholder
                    if synthesis.startswith("*Entry still in progress"):
                        synthesis = ""

                # Tags
                tags_match = re.search(r"\|\s*\*\*Tags\*\*\s*\|\s*(.*?)\s*\|", text)
                if tags_match:
                    raw = tags_match.group(1)
                    tags = [t.strip(" `") for t in raw.split(",") if t.strip(" `") and t.strip(" `") != "*None*"]

                # Quality score
                qs_match = re.search(r"\*\*Quality Score\*\*\s*\|\s*`([\d.]+)`", text)
                if qs_match:
                    quality_score = float(qs_match.group(1))
                else:
                    # Heuristic fallback for old folios without quality score field
                    quality_score = self._estimate_quality(user_prompt, synthesis, text)

                entries.append({
                    "id": entry_id,
                    "created_at": created_at,
                    "user_prompt": user_prompt,
                    "synthesis": synthesis,
                    "content": text,
                    "tags": tags,
                    "quality_score": quality_score,
                    "path": path,
                })
            except Exception as e:
                print(f" [Librarian] Note reading {fname}: {e}")
        return entries

    def _estimate_quality(self, prompt: str, synthesis: str, full_text: str) -> float:
        """Heuristic quality estimate for folios that predate the quality_score field."""
        score = 0.0
        if len(prompt) > 15:
            score += 0.2
        if len(synthesis) > 30:
            score += 0.3
        step_count = len(re.findall(r"### Step \d+:", full_text))
        if step_count >= 2:
            score += 0.2
        if re.search(r"(\$[\d,]+|\d{4}-\d{2}-\d{2}|https?://)", synthesis):
            score += 0.1
        if "recalled" in full_text.lower() and "prior memory" in full_text.lower():
            score += 0.1
        return round(min(score, 1.0), 2)

    def _infer_tags(self, text: str) -> List[str]:
        """Rule-based domain tagger. Lightweight — no LLM call."""
        t = text.lower()
        tags = []
        if any(w in t for w in ["bitcoin", "btc", "crypto", "ethereum", "eth", "price", "coin"]):
            tags.append("cryptocurrency_markets")
        if any(w in t for w in ["fibonacci", "calculate", "python", "code", "algorithm", "computation", "function"]):
            tags.append("computational_logic")
        if any(w in t for w in ["memory", "decentralized", "session", "neural", "persistence", "architecture", "library", "agent", "router", "panel"]):
            tags.append("system_architecture")
        if any(w in t for w in ["webpage", "web", "html", "domain", "article", "search", "fetch", "url"]):
            tags.append("web_research")
        if any(w in t for w in ["train", "lora", "fine-tune", "dataset", "model", "llm", "weight"]):
            tags.append("ml_training")
        return tags if tags else ["general_knowledge"]

    def _synthesize_knowledge_article(self, topic: str, folios: List[Dict[str, Any]]) -> str:
        """Writes a master synthesized Markdown article in library/knowledge/."""
        topic_slug = re.sub(r"[^a-z0-9_]", "_", topic.lower())
        path = os.path.join(self.knowledge_dir, f"{topic_slug}.md")
        now = datetime.datetime.now()
        formatted_date = now.strftime("%B %d, %Y")
        title = topic.replace("_", " ").title()

        # Sort folios by creation time for chronological narrative
        folios_sorted = sorted(folios, key=lambda f: f.get("created_at", ""))

        # Calculate cluster stats
        avg_quality = sum(f.get("quality_score", 0.0) for f in folios) / max(len(folios), 1)
        lora_eligible = [f for f in folios if f.get("quality_score", 0.0) >= self.LORA_QUALITY_THRESHOLD]

        lines: List[str] = []
        lines.append(f"# Master Knowledge Folio: {title}\n")
        lines.append("| Attribute | Value |")
        lines.append("| :--- | :--- |")
        lines.append(f"| **Domain** | `{topic}` |")
        lines.append(f"| **Compiled Date** | {formatted_date} |")
        lines.append(f"| **Contributing Folios** | {len(folios)} records |")
        lines.append(f"| **Average Quality Score** | `{avg_quality:.2f}` / 1.00 |")
        lines.append(f"| **LoRA-Eligible Folios** | {len(lora_eligible)} / {len(folios)} |")
        lines.append(f"| **Status** | Active Knowledge Node |")
        lines.append("\n---\n")

        lines.append("## 1. Executive Knowledge Synthesis\n")
        lines.append(
            f"This master folio aggregates and synthesizes {len(folios)} interaction entries "
            f"recorded in The Library related to **{title}**.\n"
        )

        # Compile a compact, evidence-linked knowledge synthesis with the configured model.
        # Keep every background compilation call small. The prior compiled
        # article carries durable knowledge forward; recent records add changes.
        previous_knowledge = ""
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    previous_knowledge = fh.read()
                marker = "## Compiled Knowledge from Evidence"
                if marker in previous_knowledge:
                    previous_knowledge = previous_knowledge.split(marker, 1)[1]
                previous_knowledge = " ".join(previous_knowledge.split())[:1800]
            except OSError:
                previous_knowledge = ""
        selected_folios = folios_sorted[-16:]
        evidence = []
        for folio in selected_folios:
            evidence.append({
                "folio_id": folio.get("id"),
                "created_at": folio.get("created_at"),
                "prompt": (folio.get("user_prompt") or "")[:180],
                "synthesis": (folio.get("synthesis") or "")[:320],
                "tags": folio.get("tags", []),
            })
        compiled_synthesis = ""
        try:
            from soul import SoulPanel
            soul_result = SoulPanel(self.base_dir, self.memory).execute({
                "entry_id": f"background-compile-{topic_slug}",
                "location": f"librarian/knowledge_compilation/{topic_slug}",
                "phase": "background_compilation",
                "next_need": f"Compile {len(selected_folios)} recent {title} records with prior compiled knowledge.",
                "memory_refs": [folio.get("id") for folio in selected_folios],
                "last_step": {"panel_id": "librarian", "action": "knowledge_compilation"},
            })
            soul_context = soul_result.get("data", {}).get("soul_context", "")
            self.gateway.grant_permission("librarian", "ai_completion")
            result = self.gateway.execute("librarian", "ai_completion", {
                "prompt": (
                    "You are The Library compiling a fresh background knowledge step. "
                    "Use only the compact identity, current location, prior compiled article, and selected records below. "
                    "Separate explicit records from inferences, preserve disagreements and dates, "
                    "do not invent missing facts, cite contributing folio IDs, and state open questions. "
                    "Carry forward durable knowledge from the prior article and add only supported changes. "
                    "Return concise Markdown.\n\n"
                    f"Library Soul and current location:\n{soul_context[:1000] or '(not loaded)'}\n\n"
                    f"Prior compiled knowledge:\n{previous_knowledge or '(none)'}\n\n"
                    "Selected recent records:\n"
                    + json.dumps(evidence, ensure_ascii=False, default=str)
                ),
                "num_predict": 550,
            })
            if isinstance(result, dict):
                compiled_synthesis = (result.get("response") or "").strip()
        except Exception:
            compiled_synthesis = ""

        # Domain-specific timeline / synthesis section
        if "crypto" in topic:
            lines.append("### Asset Price Progression and Observations\n")
            lines.append("| Timestamp | Observation | Recorded Price | Quality | Source Folio |")
            lines.append("| :--- | :--- | :--- | :--- | :--- |")
            for f in folios_sorted:
                synth = f.get("synthesis", "")
                price_match = re.search(r"\$[\d,]+(?:\.\d{2})?", synth)
                price_str = price_match.group(0) if price_match else "N/A"
                date_str = f["created_at"][:19].replace("T", " ")
                qs = f.get("quality_score", 0.0)
                lines.append(
                    f"| `{date_str}` | Bitcoin Spot Price Verification | **{price_str}** "
                    f"| `{qs:.2f}` | [{f['id']}](file://{f['path']}) |"
                )
            lines.append("")

        elif "architecture" in topic or "system" in topic or "memory" in topic:
            lines.append("### Core Architectural Principles Extracted\n")
            lines.append("- **Decoupled Panel Isolation:** No single model receives full tool dumps or full context dumps.")
            lines.append("- **Open Markdown Memory:** Every reasoning step and functioning explanation is logged in human-readable Markdown.")
            lines.append("- **Temporal Neural Trajectories:** Folios are interconnected via Hebbian graph edges that evolve over time.")
            lines.append("- **Persistent Hebbian Learning:** Edge weights survive restarts via `library/graph_state.json`.")
            lines.append("- **TF-IDF Fuzzy Recall:** Semantic recall without GPU overhead using in-process token weighting.\n")

        elif "ml_training" in topic or "lora" in topic:
            lines.append("### LoRA Training Pipeline Summary\n")
            lines.append("- Training data is distilled from high-quality episodic folios (quality_score >= 0.5).")
            lines.append("- Format: ChatML JSONL for trl/unsloth SFTTrainer.")
            lines.append("- The trained adapter is packaged into an Ollama Modelfile for local deployment.")
            lines.append("- Each training run refines the model's understanding of The Library's own architecture.\n")

        elif "computational" in topic:
            lines.append("### Computational Patterns Observed\n")
            lines.append("- Sandboxed Python execution via CodeRunnerPanel prevents host-system side effects.")
            lines.append("- Outputs are logged verbatim including stdout/stderr for full auditability.\n")

        elif "web_research" in topic:
            lines.append("### Web Research Patterns\n")
            lines.append("- DuckDuckGo search used as primary retrieval layer.")
            lines.append("- WebReaderPanel deep-fetches HTML pages and strips them to clean Markdown.")
            lines.append("- All fetched content is stored in the folio step record for future recall.\n")

        lines.append("## Compiled Knowledge from Evidence\n")
        if compiled_synthesis:
            lines.append(compiled_synthesis + "\n")
        else:
            lines.append("Model synthesis was unavailable during this pass; the source-linked timeline follows.\n")

        # Chronological folio references
        lines.append("## 2. Contributing Folio References\n")
        for f in folios_sorted:
            clean_prompt = (f.get("user_prompt") or "Interaction inquiry")[:100]
            clean_synth = (f.get("synthesis") or "Resolved")[:150]
            qs = f.get("quality_score", 0.0)
            lora_badge = " `[LoRA eligible]`" if qs >= self.LORA_QUALITY_THRESHOLD else ""
            lines.append(f"- **[{f['id']}](file://{f['path']})** (`{f['created_at'][:10]}`){lora_badge}")
            lines.append(f"  - *Prompt:* \"{clean_prompt}\"")
            lines.append(f"  - *Outcome:* {clean_synth}")
            lines.append(f"  - *Quality:* `{qs:.2f}`\n")

        lines.append("## 3. Neural Network and Memory Weight Status\n")
        lines.append(f"- High-value memory density: `{len(folios)} verified nodes`.")
        lines.append(f"- LoRA Training Status: {len(lora_eligible)} folios ready for extraction into `loras/datasets/{topic_slug}_instruct.jsonl`.")
        lines.append(f"- Average quality across cluster: `{avg_quality:.2f}` / 1.00.\n")

        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as out:
            out.write("\n".join(lines))
        os.replace(tmp_path, path)
        return path

    def _update_master_index(self, folios: List[Dict[str, Any]], articles: List[Dict[str, Any]]) -> str:
        """Generates library/master_index.md summarizing the complete library state."""
        path = os.path.join(self.base_dir, "library", "master_index.md")
        now = datetime.datetime.now()

        lines: List[str] = []
        lines.append("# The Library: Master Memory and Knowledge Index\n")
        lines.append(f"*Last Consolidated: {now.strftime('%B %d, %Y %H:%M:%S')}*\n")
        lines.append(f"- **Total Interaction Folios:** {len(folios)}")

        total_lora_eligible = sum(
            1 for f in folios if f.get("quality_score", 0.0) >= self.LORA_QUALITY_THRESHOLD
        )
        lines.append(f"- **LoRA-Eligible Folios:** {total_lora_eligible} / {len(folios)}")
        lines.append(f"- **Thematic Knowledge Domains:** {len(articles)}\n")

        lines.append("## Thematic Knowledge Folios\n")
        lines.append("| Domain Topic | Contributing Folios | Avg Quality | Knowledge Document |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for a in articles:
            # Compute avg quality for this topic's folios
            topic_folios = [f for f in folios if a["topic"].lower() in " ".join(f.get("tags", [])).lower() or a["topic"] in f.get("content", "").lower()]
            avg_q = sum(f.get("quality_score", 0.0) for f in topic_folios) / max(len(topic_folios), 1)
            lines.append(
                f"| **{a['topic'].replace('_', ' ').title()}** "
                f"| {a['folios_count']} folios "
                f"| `{avg_q:.2f}` "
                f"| [Read Folio](file://{a['path']}) |"
            )

        lines.append("\n## Recent Interaction Folios\n")
        for f in reversed(folios[-15:]):
            qs = f.get("quality_score", 0.0)
            badge = " `[LoRA]`" if qs >= self.LORA_QUALITY_THRESHOLD else ""
            lines.append(
                f"- `{f['created_at'][:19].replace('T', ' ')}` "
                f"[{f['id']}](file://{f['path']}){badge}: "
                f"*\"{f.get('user_prompt', '')[:80]}\"*"
            )

        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as out:
            out.write("\n".join(lines))
        os.replace(tmp_path, path)
        return path

    # =========================================================================
    # 2. Memory-to-LoRA Training Pipeline
    # =========================================================================

    def prepare_lora_dataset(
        self,
        topic: Optional[str] = None,
        quality_threshold: float = None,
        base_model: str = default_model(),
    ) -> Dict[str, Any]:
        """
        Distills high-quality episodic folios into instruction fine-tuning datasets.

        Outputs:
          - {topic}_instruct.jsonl  (ChatML, for trl/unsloth SFTTrainer)
          - {topic}_alpaca.json     (Alpaca format, for general use)
          - lora_config_{topic}.json
          - Modelfile.{topic}       (Ollama packaging)
          - train_lora_{topic}.py   (ready-to-run unsloth training script)
        """
        threshold = quality_threshold or self.LORA_QUALITY_THRESHOLD
        print(f" [Librarian] Distilling memory into LoRA fine-tuning dataset (threshold: {threshold})...")
        folios = self._load_all_folio_data()

        # Filter by topic if specified
        if topic:
            t_lower = topic.lower()
            folios = [
                f for f in folios
                if t_lower in " ".join(f.get("tags", [])).lower()
                or t_lower in f["content"].lower()
            ]

        # Quality-filter and deduplicate
        seen_prompts = set()
        dataset_entries = []
        alpaca_entries = []
        skipped_quality = 0
        skipped_dupe = 0

        # Build a richer system prompt that captures Library identity
        system_prompt = (
            "You are The Library, an autonomous reasoning agent operating on an open, "
            "time-aware, human-readable memory graph. You respond with precision and "
            "always cite relevant context from your memory when available. "
            "Your answers are concise, factual, and grounded in your recorded experience."
        )

        for f in sorted(folios, key=lambda x: x.get("quality_score", 0.0), reverse=True):
            prompt = f.get("user_prompt", "").strip()
            synthesis = f.get("synthesis", "").strip()
            qs = f.get("quality_score", 0.0)

            if qs < threshold:
                skipped_quality += 1
                continue
            if not prompt or not synthesis or len(prompt) < 10 or len(synthesis) < 10:
                skipped_quality += 1
                continue

            # Deduplicate by prompt fingerprint (normalised)
            norm = re.sub(r"\s+", " ", prompt.lower().strip())
            if norm in seen_prompts:
                skipped_dupe += 1
                continue
            seen_prompts.add(norm)

            # Build context from recalled memory if available
            context_hint = ""
            recalled_section = re.search(
                r"## 2\..+?Recalled.*?\n+(.*?)\n\n---", f["content"], re.DOTALL
            )
            if recalled_section:
                recalled_text = recalled_section.group(1).strip()
                if "No previous memory" not in recalled_text and len(recalled_text) > 10:
                    context_hint = f"\n[Context from memory: {recalled_text[:300]}]"

            # ChatML / OpenAI JSONL format
            dataset_entries.append({
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt + context_hint},
                    {"role": "assistant", "content": synthesis},
                ],
                "metadata": {
                    "folio_id": f["id"],
                    "created_at": f["created_at"],
                    "quality_score": qs,
                    "domain": f.get("tags", ["general"]),
                },
            })

            # Alpaca format
            alpaca_entries.append({
                "instruction": prompt,
                "input": context_hint.strip(),
                "output": synthesis,
            })

        topic_tag = re.sub(r"[^a-z0-9_]", "_", topic.lower()) if topic else "master_library"
        jsonl_path = os.path.join(self.datasets_dir, f"{topic_tag}_instruct.jsonl")
        alpaca_path = os.path.join(self.datasets_dir, f"{topic_tag}_alpaca.json")

        # Atomic writes
        tmp = jsonl_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as out:
            for item in dataset_entries:
                out.write(json.dumps(item) + "\n")
        os.replace(tmp, jsonl_path)

        tmp = alpaca_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as out:
            json.dump(alpaca_entries, out, indent=2)
        os.replace(tmp, alpaca_path)

        config_path = self._generate_training_config(topic_tag, len(dataset_entries), base_model)
        modelfile_path = self._generate_ollama_modelfile(topic_tag, base_model)
        script_path = self._generate_training_script(topic_tag, jsonl_path, base_model)

        print(
            f" [Librarian] LoRA dataset saved: {len(dataset_entries)} examples "
            f"({skipped_quality} below threshold, {skipped_dupe} duplicates skipped)"
        )
        return {
            "status": "success",
            "topic": topic_tag,
            "training_samples": len(dataset_entries),
            "skipped_quality": skipped_quality,
            "skipped_duplicates": skipped_dupe,
            "quality_threshold": threshold,
            "jsonl_dataset_path": jsonl_path,
            "alpaca_dataset_path": alpaca_path,
            "train_config_path": config_path,
            "modelfile_path": modelfile_path,
            "training_script_path": script_path,
        }

    def _generate_training_config(self, topic: str, sample_count: int, base_model: str) -> str:
        """Generates training parameters config for LoRA fine-tuning."""
        path = os.path.join(self.loras_dir, f"lora_config_{topic}.json")

        # Auto-scale batch size and rank based on sample count
        rank = 16 if sample_count < 500 else 32
        batch_size = 1 if sample_count < 50 else 2
        epochs = max(3, min(10, math.ceil(200 / max(sample_count, 1))))

        config = {
            "model_base": base_model,
            "task_type": "CAUSAL_LM",
            "training_framework": "unsloth",  # falls back to trl/peft if unsloth unavailable
            "lora_parameters": {
                "r": rank,
                "lora_alpha": rank * 2,
                "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                "lora_dropout": 0.05,
                "bias": "none",
                "use_rslora": True,  # scaled rank normalisation for stability
            },
            "training_parameters": {
                "learning_rate": 2e-4,
                "num_train_epochs": epochs,
                "per_device_train_batch_size": batch_size,
                "gradient_accumulation_steps": max(1, 4 // batch_size),
                "warmup_ratio": 0.05,
                "lr_scheduler_type": "cosine",
                "fp16": False,
                "bf16": True,  # Ampere+ GPUs
                "optim": "adamw_8bit",
                "dataset_samples": sample_count,
                "max_seq_length": 2048,
                "dataset_format": "chatml",
                "output_adapter_path": os.path.join(self.weights_dir, f"{topic}_lora"),
            },
            "dataset": {
                "jsonl_path": os.path.join(self.datasets_dir, f"{topic}_instruct.jsonl"),
                "split": "train",
                "test_size": 0.0,
            },
        }
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        os.replace(tmp, path)
        return path

    def _generate_ollama_modelfile(self, topic: str, base_model: str) -> str:
        """Generates an Ollama Modelfile to package the fine-tuned adapter."""
        path = os.path.join(self.loras_dir, f"Modelfile.{topic}")
        adapter_path = os.path.join(self.weights_dir, f"{topic}_lora")
        content = (
            f"# Ollama Modelfile for The Library ({topic} LoRA)\n"
            f"# Generated by TheLibrarian on {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
            f"FROM {base_model}\n\n"
            f"# Path to the distilled LoRA adapter weights directory\n"
            f"# Run: ollama create library-{topic.replace('_', '-')} -f {path}\n"
            f"ADAPTER {adapter_path}\n\n"
            f"PARAMETER temperature 0.15\n"
            f"PARAMETER top_p 0.9\n"
            f"PARAMETER repeat_penalty 1.1\n"
            f"PARAMETER stop \"<|im_end|>\"\n"
            f"PARAMETER stop \"<|im_start|>\"\n\n"
            f"SYSTEM \"\"\"\n"
            f"You are The Library, an autonomous reasoning agent operating on an open,\n"
            f"time-aware, human-readable memory graph. Your responses are grounded in\n"
            f"your recorded episodic experience. You internalize patterns from your\n"
            f"persistent folios and apply them with precision and transparency.\n"
            f"\"\"\"\n"
        )
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp, path)
        return path

    def _generate_training_script(
        self, topic: str, jsonl_path: str, base_model: str
    ) -> str:
        """
        Generates a ready-to-run Python training script using unsloth
        (with trl SFTTrainer fallback). This script can be run directly:
            python loras/train_lora_{topic}.py
        """
        path = os.path.join(self.loras_dir, f"train_lora_{topic}.py")
        adapter_output = os.path.join(self.weights_dir, f"{topic}_lora")
        config_path = os.path.join(self.loras_dir, f"lora_config_{topic}.json")

        script = f'''#!/usr/bin/env python3
"""
LoRA Fine-Tuning Script — The Library Memory LoRA
Topic: {topic}
Generated: {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

Usage:
    pip install unsloth trl transformers datasets peft bitsandbytes
    python {os.path.basename(path)}

This script trains a LoRA adapter on The Library\'s distilled memory dataset.
The resulting adapter embeds the agent\'s accumulated knowledge into the base model,
allowing it to recall patterns from its episodic folios natively without retrieval.

After training, register with Ollama:
    ollama create library-{topic.replace("_", "-")} -f loras/Modelfile.{topic}
"""

import json
import os
import sys

DATASET_PATH = "{jsonl_path}"
ADAPTER_OUTPUT = "{adapter_output}"
CONFIG_PATH = "{config_path}"
BASE_MODEL = "{base_model}"
MAX_SEQ_LEN = 2048

# ------------------------------------------------------------------
# Load config
# ------------------------------------------------------------------
with open(CONFIG_PATH) as f:
    config = json.load(f)

lora_params = config["lora_parameters"]
train_params = config["training_parameters"]

print(f"[LoRA Trainer] Dataset: {{DATASET_PATH}}")
print(f"[LoRA Trainer] Base model: {{BASE_MODEL}}")
print(f"[LoRA Trainer] Output adapter: {{ADAPTER_OUTPUT}}")
print(f"[LoRA Trainer] Samples: {{train_params['dataset_samples']}}")
print(f"[LoRA Trainer] Epochs: {{train_params['num_train_epochs']}}")

# ------------------------------------------------------------------
# Load dataset
# ------------------------------------------------------------------
from datasets import Dataset

rows = []
with open(DATASET_PATH) as f:
    for line in f:
        line = line.strip()
        if line:
            rows.append(json.loads(line))

if not rows:
    print("[LoRA Trainer] ERROR: No training data found. Run /lora first.")
    sys.exit(1)

print(f"[LoRA Trainer] Loaded {{len(rows)}} training examples.")

# ------------------------------------------------------------------
# Format as ChatML text
# ------------------------------------------------------------------
def format_chatml(example):
    parts = []
    for msg in example["messages"]:
        role = msg["role"]
        content = msg["content"]
        parts.append(f"<|im_start|>{{role}}\\n{{content}}<|im_end|>")
    parts.append("<|im_start|>assistant\\n")
    return {{"text": "\\n".join(parts)}}

raw_dataset = Dataset.from_list(rows)
dataset = raw_dataset.map(format_chatml, remove_columns=["messages", "metadata"])
print(f"[LoRA Trainer] Dataset formatted.")

# ------------------------------------------------------------------
# Try unsloth first; fall back to standard transformers + peft
# ------------------------------------------------------------------
try:
    from unsloth import FastLanguageModel
    import torch

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LEN,
        dtype=None,      # auto-detect bf16 / fp16
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_params["r"],
        lora_alpha=lora_params["lora_alpha"],
        target_modules=lora_params["target_modules"],
        lora_dropout=lora_params["lora_dropout"],
        bias=lora_params["bias"],
        use_rslora=lora_params.get("use_rslora", True),
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    from trl import SFTTrainer
    from transformers import TrainingArguments

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN,
        args=TrainingArguments(
            output_dir=ADAPTER_OUTPUT,
            num_train_epochs=train_params["num_train_epochs"],
            per_device_train_batch_size=train_params["per_device_train_batch_size"],
            gradient_accumulation_steps=train_params["gradient_accumulation_steps"],
            warmup_ratio=train_params.get("warmup_ratio", 0.05),
            learning_rate=train_params["learning_rate"],
            lr_scheduler_type=train_params.get("lr_scheduler_type", "cosine"),
            bf16=train_params.get("bf16", True),
            fp16=train_params.get("fp16", False),
            optim=train_params.get("optim", "adamw_8bit"),
            logging_steps=10,
            save_strategy="epoch",
            report_to="none",
        ),
    )

    print("[LoRA Trainer] Starting unsloth training...")
    trainer.train()
    model.save_pretrained(ADAPTER_OUTPUT)
    tokenizer.save_pretrained(ADAPTER_OUTPUT)
    print(f"[LoRA Trainer] Training complete. Adapter saved to: {{ADAPTER_OUTPUT}}")

except ImportError:
    # ---- Standard transformers + peft fallback ----
    print("[LoRA Trainer] unsloth not available, falling back to transformers + peft...")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
    from transformers import DataCollatorForSeq2Seq
    from peft import get_peft_model, LoraConfig, TaskType

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_params["r"],
        lora_alpha=lora_params["lora_alpha"],
        target_modules=lora_params["target_modules"],
        lora_dropout=lora_params["lora_dropout"],
        bias=lora_params["bias"],
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    def tokenize(example):
        return tokenizer(
            example["text"],
            truncation=True,
            max_length=MAX_SEQ_LEN,
            padding=False,
        )

    tokenized = dataset.map(tokenize, remove_columns=["text"])

    args = TrainingArguments(
        output_dir=ADAPTER_OUTPUT,
        num_train_epochs=train_params["num_train_epochs"],
        per_device_train_batch_size=train_params["per_device_train_batch_size"],
        gradient_accumulation_steps=train_params["gradient_accumulation_steps"],
        learning_rate=train_params["learning_rate"],
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt"),
    )

    print("[LoRA Trainer] Starting standard peft training...")
    trainer.train()
    model.save_pretrained(ADAPTER_OUTPUT)
    tokenizer.save_pretrained(ADAPTER_OUTPUT)
    print(f"[LoRA Trainer] Training complete. Adapter saved to: {{ADAPTER_OUTPUT}}")


print("\\n[LoRA Trainer] Done! Register with Ollama:")
print(f"  ollama create library-{topic.replace("_", "-")} -f loras/Modelfile.{topic}")
'''

        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(script)
        os.replace(tmp, path)
        # Make executable
        os.chmod(path, 0o755)
        return path

    # =========================================================================
    # 3. Memory Health Metrics
    # =========================================================================

    def get_memory_status(self) -> Dict[str, Any]:
        """Returns comprehensive diagnostic metrics of the living memory web."""
        folios = self._load_all_folio_data()

        knowledge_files = (
            [f for f in os.listdir(self.knowledge_dir) if f.endswith(".md")]
            if os.path.exists(self.knowledge_dir) else []
        )
        dataset_files = (
            [f for f in os.listdir(self.datasets_dir) if f.endswith(".jsonl")]
            if os.path.exists(self.datasets_dir) else []
        )
        script_files = (
            [f for f in os.listdir(self.loras_dir) if f.startswith("train_lora_") and f.endswith(".py")]
            if os.path.exists(self.loras_dir) else []
        )

        # Tag distribution
        tag_counts: Dict[str, int] = {}
        for f in folios:
            for t in f.get("tags", []):
                tag_counts[t] = tag_counts.get(t, 0) + 1

        # Quality distribution
        lora_eligible = [f for f in folios if f.get("quality_score", 0.0) >= self.LORA_QUALITY_THRESHOLD]
        quality_scores = sorted([f.get("quality_score", 0.0) for f in folios], reverse=True)
        avg_quality = sum(quality_scores) / max(len(quality_scores), 1)

        # Neural web stats (from memory object)
        neural_stats = {}
        if hasattr(self.memory, "get_time_aware_stats"):
            neural_stats = self.memory.get_time_aware_stats()

        # Recommendations
        recommendations = []
        if len(lora_eligible) >= 10 and not dataset_files:
            recommendations.append(f"Run /lora to distill {len(lora_eligible)} eligible folios into a training dataset.")
        if neural_stats.get("cold_prune_candidates", 0) > 10:
            recommendations.append(f"Run /prune to archive {neural_stats['cold_prune_candidates']} cold nodes and keep the graph lightweight.")
        if len(folios) >= 20 and not knowledge_files:
            recommendations.append("Run /consolidate to synthesize accumulated experience into Master Knowledge Folios.")

        return {
            "total_interaction_folios": len(folios),
            "lora_eligible_folios": len(lora_eligible),
            "average_quality_score": round(avg_quality, 3),
            "consolidated_knowledge_articles": len(knowledge_files),
            "lora_datasets_prepared": len(dataset_files),
            "lora_training_scripts": len(script_files),
            "tag_distribution": tag_counts,
            "knowledge_articles": knowledge_files,
            "datasets": dataset_files,
            "training_scripts": script_files,
            "neural_web_stats": neural_stats,
            "recommendations": recommendations,
        }

    def run_prune(self, dry_run: bool = True) -> Dict[str, Any]:
        """Convenience wrapper: calls memory.prune_cold_nodes()."""
        if hasattr(self.memory, "prune_cold_nodes"):
            return self.memory.prune_cold_nodes(dry_run=dry_run)
        return {"error": "Memory does not support pruning."}
