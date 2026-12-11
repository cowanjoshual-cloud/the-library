import json
import os
import sys
from typing import Dict, Any, Optional

from model_registry import ModelRegistry
from gateway import ToolGateway
from panels import PanelRegistry, BasePanel, CustomPanel
from memory import TheLibraryMemory, LibraryEntry
from lora_manager import LoRAManager
from session_manager import SessionManager
from router_dynamic import DynamicRouter

class TheLibrary:
    """
    'The Library' Agent.
    An agentic architecture organized entirely around an open, human-readable,
    trackable Library of memory.
    The agent IS the Library. Its fundamental job is to create and complete
    Library Entries, coordinating decoupled panels via a dynamic router loop.
    """
    def __init__(self, base_dir: Optional[str] = None):
        configured_home = base_dir or os.environ.get("LIBRARY_HOME")
        self.base_dir = os.path.abspath(configured_home or os.path.dirname(os.path.abspath(__file__)))
        
        # 1. Open Memory Core (Markdown-backed)
        self.memory = TheLibraryMemory(storage_dir=os.path.join(self.base_dir, "library"))
        
        # 2. Infrastructure & Model Discovery
        self.model_registry = ModelRegistry()
        self.gateway = ToolGateway()
        self.lora_manager = LoRAManager(base_dir=self.base_dir)
        
        # 3. Decoupled Panel System (can be modified and added at runtime)
        self.panel_registry = PanelRegistry(self.model_registry, self.gateway, memory=self.memory)
        
        # 4. Session Manager
        self.session_manager = SessionManager(self.memory)
        
        # 5. Dynamic Router (handles the bouncing coordination loop)
        self.router = DynamicRouter(self.gateway, self.panel_registry)

        # 6. The Librarian Engine (Background Memory Consolidation & LoRA Pipeline)
        from librarian import TheLibrarian
        self.librarian = TheLibrarian(self.memory, self.gateway, base_dir=self.base_dir)

    # -------------------------------------------------------------
    # Memory Consolidation & LoRA Pipeline
    # -------------------------------------------------------------
    def consolidate_memory(self, min_cluster_size: int = 1) -> Dict[str, Any]:
        """Triggers the Librarian to consolidate folios into knowledge articles."""
        return self.librarian.consolidate_memory(min_cluster_size=min_cluster_size)

    def prepare_lora_dataset(self, topic: Optional[str] = None, quality_threshold: float = 0.5) -> Dict[str, Any]:
        """Distills high-value memories into fine-tuning JSONL & Modelfile."""
        return self.librarian.prepare_lora_dataset(topic=topic, quality_threshold=quality_threshold)

    def get_memory_status(self) -> Dict[str, Any]:
        """Returns time-aware memory statistics and neural edge metrics."""
        return self.librarian.get_memory_status()

    def prune_memory(self, dry_run: bool = True) -> Dict[str, Any]:
        """Archives cold, low-activation nodes to keep the active graph lightweight."""
        return self.librarian.run_prune(dry_run=dry_run)

    def get_graph_edges(self):
        """Returns Hebbian edges for graph visualisation."""
        if hasattr(self.memory, 'get_graph_edges'):
            return self.memory.get_graph_edges()
        return []

    def get_memory_summary(self):
        """Returns all node summaries for the UI memory inspector."""
        if hasattr(self.memory, 'get_all_entries_summary'):
            return self.memory.get_all_entries_summary()
        return []

    # -------------------------------------------------------------
    # Dynamic Panel Management (Runtime Extensibility)
    # -------------------------------------------------------------
    def add_panel(self, panel: BasePanel):
        """Adds a new panel to the agent at runtime."""
        self.panel_registry.register(panel)
        print(f" [Library] Successfully added panel: {panel.name} ({panel.id})")

    def create_panel(self, panel_id: str, name: str = "", description: str = "", capabilities: list = None, code: str = None):
        """Creates or hotloads a panel on the fly from inside the program."""
        return self.panel_registry.create_panel(panel_id, name, description, capabilities, code)

    def modify_panel(self, panel_id: str, **updates) -> bool:
        """Modifies an existing panel's configuration or capabilities at runtime."""
        return self.panel_registry.modify(panel_id, **updates)

    def remove_panel(self, panel_id: str) -> bool:
        """Removes a panel from the agent at runtime."""
        import hot_panels
        hot_panels.remove(panel_id)
        return self.panel_registry.remove(panel_id)

    def list_panels(self):
        """Returns metadata for all available panels."""
        return self.panel_registry.list_panels()

    # -------------------------------------------------------------
    # Core Processing Loop: The Library Entry Lifecycle
    # -------------------------------------------------------------
    def process_input(self, session_name: str, user_input: str, model: Optional[str] = None) -> Dict[str, Any]:
        """
        Processes user input following The Library's architecture:
        1. Chat input arrives -> sends to The Library.
        2. The Library opens an open, trackable Library Entry (Markdown).
        3. Memory search & recall across prior library entries.
        4. Hand off to Dynamic Router.
        5. Router bounces between Library, Prompt Optimizer, and Panels.
        6. Results return to Library; entry is finalized and saved as human-readable Markdown.
        7. Returns final clean output and path to the open folio.
        """
        print(f"\n{'='*70}")
        print(f" [Library] Incoming prompt for session '{session_name}':")
        print(f"  \"{user_input}\"")
        print(f"{'='*70}")

        # Step 1: Session Management
        session = self.session_manager.load_session(session_name)
        if not session:
            print(f" [Library] Initializing new session: '{session_name}'")
            session = self.session_manager.create_session(session_name)

        # Step 0: Hotload prompt into Memory Panel (working memory)
        try:
            mp = self.panel_registry.get("memory")
            if mp:
                mp.execute({"action": "hotload", "prompt": user_input})
        except Exception:
            pass

        # Step 2: Open a new Library Entry
        entry: LibraryEntry = self.memory.create_entry(
            user_prompt=user_input,
            session_id=session.id,
            session_name=session.name
        )
        print(f" [Library] Opened new Folio: '{entry.id}' (Title: {entry.title})")

        # Step 3: Memory Recall across previous Library entries
        recalled_nodes = self.memory.recall(user_input, depth=2)
        print(f" [Library] Recalled {len(recalled_nodes)} relevant context node(s) from memory.")
        if recalled_nodes:
            entry.add_recalled_context(recalled_nodes)
            # Add links to referenced nodes
            for node in recalled_nodes:
                if "entry_id" in node:
                    entry.links.append(node["entry_id"])

        # Step 4: Route through the Dynamic Router & Bouncing Coordination Loop
        print(f" [Library] Dispatching entry to Prompt Router for panel coordination...")
        coord_result = self.router.coordinate_entry(
            entry=entry,
            session_history=session.get_recent_history(max_turns=4) if hasattr(session, "get_recent_history") else session.history[-4:],
            synthesis_model=model
        )

        final_answer = coord_result.get("final_answer", "")

        # Record panel outputs into Memory Panel working memory
        try:
            mp = self.panel_registry.get("memory")
            if mp:
                step_records = coord_result.get("steps") or [s.to_dict() for s in entry.steps]
                mp.execute({"action": "hotload", "prompt": user_input, "panel_outputs": step_records})
                mp.execute({"action": "synthesize"})
        except Exception:
            pass

        # Step 5: Save and Persist the Complete Human-Readable Markdown Entry
        entry_md_path = self.memory.save_entry(entry)
        print(f" [Library] Folio completed & saved to: {entry_md_path}")

        # Step 6: Update Session with Turns and Folio Reference
        session.add_turn("user", user_input, entry_id=entry.id)
        session.add_turn("assistant", final_answer, entry_id=entry.id)
        self.session_manager.save_session(session.id)

        print(f" [Library] Final Result: {final_answer}")
        print(f"{'='*70}\n")

        panel_trace = [{
            "panel": st.get("panel_id"),
            "action": st.get("action"),
            "functioning": st.get("functioning_explanation"),
            "input_data": st.get("input_data"),
            "output_data": st.get("output_data")
        } for st in [x.to_dict() for x in entry.steps]]
        result = {
            "status": "success",
            "entry_id": entry.id,
            "markdown_path": entry_md_path,
            "final_answer": final_answer,
            "steps_count": len(entry.steps),
            "recalled_nodes_count": len(recalled_nodes),
            "panel_trace": panel_trace,
            "markdown_content": entry.to_markdown()
        }
        # Surface the raw panel output alongside the synthesized answer so the
        # user can see exactly what the panels produced (full transparency).
        if coord_result.get("raw_final"):
            result["raw_final"] = coord_result["raw_final"]
        return result

    def read_entry(self, entry_id: str) -> Optional[str]:
        """Reads a specific library entry markdown file directly."""
        path = os.path.join(self.base_dir, "library", "entries", f"{entry_id}.md")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        return None

    def interactive_cli(self):
        """Interactive terminal session with The Library."""
        print("\n" + "="*70)
        print("🏛️  WELCOME TO 'THE LIBRARY' INTERACTIVE REPL")
        print("Type your inquiry, or use commands: /panels, /entries, /help, /quit")
        print("="*70 + "\n")
        session_name = "InteractiveSession"

        while True:
            try:
                user_msg = input("\n👤 User> ").strip()
                if not user_msg:
                    continue
                if user_msg in ["/quit", "/exit", "quit", "exit"]:
                    print("Exiting The Library. Farewell.")
                    break
                elif user_msg == "/panels":
                    print("\nRegistered Panels:")
                    for p in self.list_panels():
                        print(f" - [{p['id']}] {p['name']}: {p['description']}")
                    continue
                elif user_msg == "/entries":
                    entries_dir = os.path.join(self.base_dir, "library", "entries")
                    files = [f for f in os.listdir(entries_dir) if f.endswith(".md")] if os.path.exists(entries_dir) else []
                    print(f"\nPersisted Folios ({len(files)} total):")
                    for f in files[-10:]:
                        print(f" - {f}")
                    continue
                elif user_msg == "/consolidate":
                    print("\nTriggering Librarian memory consolidation...")
                    c_res = self.consolidate_memory()
                    print(f"Consolidation complete: {c_res.get('topics_synthesized', 0)} master articles compiled.")
                    continue
                elif user_msg.startswith("/lora"):
                    parts = user_msg.split(maxsplit=1)
                    topic_arg = parts[1] if len(parts) > 1 else None
                    print("\nPreparing LoRA training datasets...")
                    l_res = self.prepare_lora_dataset(topic=topic_arg)
                    print(f"LoRA dataset ready: {l_res.get('training_samples', 0)} samples saved.")
                    print(f" - JSONL:   {l_res.get('jsonl_dataset_path')}")
                    print(f" - Script:  {l_res.get('training_script_path')}")
                    print(f" - Modelfile: {l_res.get('modelfile_path')}")
                    print(f" - Skipped (quality): {l_res.get('skipped_quality', 0)} | Dupes: {l_res.get('skipped_duplicates', 0)}")
                    continue
                elif user_msg == "/status":
                    status = self.get_memory_status()
                    nw = status.get('neural_web_stats', {})
                    print("\n  The Library: Memory & Neural Network Status")
                    print(f" - Total Interaction Folios : {status.get('total_interaction_folios')}")
                    print(f" - LoRA-Eligible Folios     : {status.get('lora_eligible_folios')} (quality >= 0.5)")
                    print(f" - Avg Quality Score        : {status.get('average_quality_score', 0):.3f}")
                    print(f" - Master Knowledge Articles: {status.get('consolidated_knowledge_articles')}")
                    print(f" - LoRA Datasets Prepared   : {status.get('lora_datasets_prepared')}")
                    print(f" - Training Scripts Ready   : {status.get('lora_training_scripts')}")
                    print(f" - Hebbian Edges            : {nw.get('reinforced_hebbian_edges', 0)}")
                    print(f" - Avg Activation Strength  : {nw.get('average_activation_strength', 0):.3f}")
                    print(f" - Cold Prune Candidates    : {nw.get('cold_prune_candidates', 0)}")
                    print(f" - Archived Folios          : {nw.get('archived_folios', 0)}")
                    print(f" - Domains: {status.get('tag_distribution')}")
                    recs = status.get('recommendations', [])
                    if recs:
                        print("\n  Recommendations:")
                        for r in recs:
                            print(f"   > {r}")
                    continue
                elif user_msg.startswith("/prune"):
                    dry = "--confirm" not in user_msg
                    if dry:
                        print("\n[Prune] Running dry-run (use /prune --confirm to actually archive cold nodes)...")
                    else:
                        print("\n[Prune] Archiving cold nodes...")
                    prune_res = self.prune_memory(dry_run=dry)
                    print(f" - Pruned: {prune_res.get('pruned_count')} | Kept: {prune_res.get('kept_count')}")
                    if prune_res.get('pruned_entries'):
                        for eid in prune_res['pruned_entries'][:5]:
                            print(f"   archived: {eid}")
                    continue
                elif user_msg == "/graph":
                    edges = self.get_graph_edges()
                    print(f"\n  Hebbian Graph: {len(edges)} active edges")
                    for e in sorted(edges, key=lambda x: x['weight'], reverse=True)[:10]:
                        print(f"   {e['source'][:30]} <-> {e['target'][:30]}  weight={e['weight']:.2f}")
                    continue
                elif user_msg == "/help":
                    print("\nCommands:")
                    print("  /panels          - List all registered panels")
                    print("  /entries         - List recent library folios")
                    print("  /consolidate     - Run Librarian memory consolidation")
                    print("  /lora [topic]    - Distill memories into LoRA training dataset")
                    print("  /status          - Full memory & neural network diagnostics")
                    print("  /prune           - Dry-run cold node pruning report")
                    print("  /prune --confirm - Actually archive cold nodes")
                    print("  /graph           - Show top Hebbian graph edges")
                    print("  /quit            - Exit")
                    print("Or enter any regular inquiry.")
                    continue

                res = self.process_input(session_name, user_msg)
                print(f"\n📚 Library Response:\n{res['final_answer']}")
                print(f"\n[Folio saved to: {res['markdown_path']}]")

            except (KeyboardInterrupt, EOFError):
                print("\nSession interrupted. Farewell.")
                break


if __name__ == "__main__":
    lib = TheLibrary()

    if "--interactive" in sys.argv or "-i" in sys.argv:
        lib.interactive_cli()
    else:
        print("\n--- 📚 RUNNING THE LIBRARY AGENT DEMONSTRATION ---")
        print(f"Registered Panels: {[p['name'] for p in lib.list_panels()]}\n")

        # 1. Primary Test Case: Web search for current Bitcoin price
        # Chat Input -> Library Entry -> Memory Recall -> Router -> Prompt Optimizer -> Search Panel -> Library Complete
        result = lib.process_input(
            session_name="CryptoResearchSession",
            user_input="Hey there! I'm researching cryptocurrency today. Could you check the current price of bitcoin for me?"
        )

        print("\n--- 📄 GENERATED HUMAN-READABLE LIBRARY ENTRY (PREVIEW) ---")
        print(result["markdown_content"][:1200] + "\n... [TRUNCATED FOR DISPLAY] ...\n")

        # 2. Test Dynamic Panel Addition from within the Agent Program
        print("\n--- 🧩 TESTING DYNAMIC PANEL ADDITION AT RUNTIME ---")
        def note_taking_handler(input_data: Dict[str, Any], context: Optional[Dict[str, Any]] = None):
            note = input_data.get("note", "")
            return {
                "origin": "note_taker",
                "status": "success",
                "data": {"archived_note": f"ARCHIVED: {note}"},
                "functioning": f"Custom Note Taker archived note with length {len(note)} chars."
            }

        custom_panel = CustomPanel(
            panel_id="note_taker",
            name="Custom Research Note Taker",
            description="Records structured research summaries into the archive.",
            capabilities=["archival", "note_taking"],
            handler=note_taking_handler
        )
        lib.add_panel(custom_panel)
        print(f"Updated Available Panels: {[p['name'] for p in lib.list_panels()]}")

        # 3. Follow-up query verifying memory recall of the first entry
        print("\n--- 🧠 TESTING MULTI-TURN MEMORY RECALL FROM LIBRARY ---")
        result_followup = lib.process_input(
            session_name="CryptoResearchSession",
            user_input="What was the price of bitcoin we just checked earlier?"
        )

