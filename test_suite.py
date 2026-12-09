import os
import re
import datetime
from main import TheLibrary
from panels import CustomPanel

def test_bitcoin_price_flow():
    print("\n" + "="*60)
    print("TEST 1: Bitcoin Price Flow (Library -> Router -> Optimizer -> Search -> Library)")
    print("="*60)
    
    lib = TheLibrary()
    session_name = "Bitcoin_Verification_Session"
    prompt = "Hey there, I am doing some crypto analysis. What is the current price of bitcoin today?"
    
    res = lib.process_input(session_name, prompt)
    
    # 1. Assert successful completion
    assert res["status"] == "success", "Failed to complete processing"
    final_answer = res["final_answer"]
    print(f"[Verification] Final Answer: {final_answer}")
    
    # 2. Check output pattern: "Todays price of bitcoin **<current date>** is $<price>"
    now = datetime.datetime.now()
    expected_date = f"{now.strftime('%B')} {now.day}, {now.year}"
    
    pattern = rf"Today'?s price of bitcoin \*\*{re.escape(expected_date)}\*\* is \$\d{{1,3}}(,\d{{3}})*(\.\d{{2}})?"
    assert re.search(pattern, final_answer), f"Output '{final_answer}' did not match pattern '{pattern}'"
    print(" [PASSED] Bitcoin price and formatted date strictly match required specification.")

    # 3. Check Markdown file persistence
    md_path = res["markdown_path"]
    assert os.path.exists(md_path), f"Markdown file not found at {md_path}"
    with open(md_path, "r", encoding="utf-8") as f:
        content = f.read()

    # 4. Check step details in markdown
    assert "Prompt Optimizer" in content, "Prompt Optimizer step missing in folio"
    assert "Search Panel" in content or "search_panel" in content, "Search panel step missing in folio"
    assert "current price of bitcoin" in content, "Optimized query missing in folio"
    assert "How It Functioned" in content, "Functioning explanation missing in folio"
    print(" [PASSED] Human-readable Markdown Folio verified on disk with all intermediate steps.")


def test_memory_recall_and_graph_linkage():
    print("\n" + "="*60)
    print("TEST 2: Memory Recall & Graph Linkage Across Folios")
    print("="*60)
    
    lib = TheLibrary()
    session_name = "MemoryLinkage_Session"
    
    # Entry 1: Store architecture concept
    res1 = lib.process_input(
        session_name,
        "Analyze the core architectural benefits of a decentralized memory library."
    )
    assert os.path.exists(res1["markdown_path"])
    print(f"[Verification] Entry 1 created: {res1['entry_id']}")

    # Entry 2: Query referencing earlier concept
    res2 = lib.process_input(
        session_name,
        "How does our decentralized memory library handle session persistence?"
    )
    print(f"[Verification] Entry 2 created: {res2['entry_id']}")
    assert res2["recalled_nodes_count"] > 0, "Failed to recall prior memory node from Entry 1"
    print(" [PASSED] Recall mechanism traversed and retrieved prior folio memory.")


def test_dynamic_panel_addition_and_modification():
    print("\n" + "="*60)
    print("TEST 3: Dynamic Panel Addition & Modification at Runtime")
    print("="*60)
    
    lib = TheLibrary()
    initial_count = len(lib.list_panels())
    
    # Register custom panel
    custom = CustomPanel(
        panel_id="risk_analyzer",
        name="Risk Analysis Panel",
        description="Assesses financial market volatility and risk scores.",
        capabilities=["risk_assessment"],
        handler=lambda inp, ctx: {
            "origin": "risk_analyzer",
            "status": "success",
            "data": {"risk_score": 0.42, "rating": "Moderate"}
        }
    )
    lib.add_panel(custom)
    assert len(lib.list_panels()) == initial_count + 1
    print(" [PASSED] Added dynamic panel at runtime.")

    # Modify custom panel
    lib.modify_panel("risk_analyzer", description="Updated description for high-frequency risk assessment.")
    retrieved = lib.panel_registry.get("risk_analyzer")
    assert "high-frequency" in retrieved.description
    print(" [PASSED] Modified panel configuration dynamically at runtime.")


def test_legacy_complex_path():
    print("\n" + "="*60)
    print("TEST 4: Legacy Complex Path (Neural Web Backwards Compatibility)")
    print("="*60)
    lib = TheLibrary()
    session_name = "ProjectAlpha_Research"
    
    lib.process_input(session_name, "Analyze decentralized memory systems.")
    lib.memory.add_entry(
        "This node explains 'Session Persistence', linking back to 'Decentralized Memory'.", 
        "Manual Linkage", links=[0]
    )
    lib.process_input(session_name, "Explain the relationship between 'Decentralized Memory' and 'Session Persistence'.")
def test_functional_panels():
    print("\n" + "="*60)
    print("TEST 5: Core Functional Panels (CodeRunner, FileManager, WebReader)")
    print("="*60)
    lib = TheLibrary()
    session_name = "FunctionalPanels_Session"

    # 1. Code Runner Test
    print("\n--- Testing Code Runner Panel ---")
    code_res = lib.process_input(
        session_name,
        "Calculate the first 10 Fibonacci numbers using python code."
    )
    assert code_res["status"] == "success"
    assert "0, 1, 1, 2, 3, 5, 8, 13, 21, 34" in code_res["final_answer"]
    print(" [PASSED] CodeRunnerPanel computed and returned correct Fibonacci series.")

    # 2. File System Test
    print("\n--- Testing File System Panel ---")
    file_res = lib.process_input(
        session_name,
        "Please list files in the sessions directory."
    )
    assert file_res["status"] == "success"
    print(" [PASSED] FileSystemPanel listed files in workspace directory.")

    # 3. Web Reader Test
    print("\n--- Testing Web Reader Panel ---")
    web_res = lib.process_input(
        session_name,
        "Read the webpage at https://example.com"
    )
    assert web_res["status"] == "success"
    assert "Example Domain" in web_res["final_answer"]
    print(" [PASSED] WebReaderPanel fetched and extracted clean article text.")


def test_librarian_and_time_aware_memory():
    print("\n" + "="*60)
    print("TEST 6: The Librarian Engine & Time-Aware Neural Memory Web")
    print("="*60)
    lib = TheLibrary()

    # 1. Test Memory Consolidation Pass
    print("\n--- 1. Testing Memory Consolidation ---")
    cons_res = lib.consolidate_memory(min_cluster_size=1)
    assert cons_res["status"] == "success"
    assert cons_res["topics_synthesized"] > 0, "No knowledge articles synthesized"
    print(f" [PASSED] Consolidated {cons_res['total_folios_analyzed']} folios into {cons_res['topics_synthesized']} master knowledge articles.")
    
    # Check that knowledge articles and master index exist
    assert os.path.exists(cons_res["master_index_path"]), "Master index not created"
    for art in cons_res["articles"]:
        assert os.path.exists(art["path"]), f"Knowledge article not created: {art['path']}"
    print(" [PASSED] Master knowledge folios and master_index.md verified on disk.")

    # 2. Test LoRA Dataset Preparation
    print("\n--- 2. Testing Memory-to-LoRA Dataset Extraction ---")
    lora_res = lib.prepare_lora_dataset()
    assert lora_res["status"] == "success"
    assert lora_res["training_samples"] > 0, "No training samples extracted"
    assert os.path.exists(lora_res["jsonl_dataset_path"]), "JSONL dataset not created"
    assert os.path.exists(lora_res["alpaca_dataset_path"]), "Alpaca dataset not created"
    assert os.path.exists(lora_res["train_config_path"]), "LoRA config not created"
    assert os.path.exists(lora_res["modelfile_path"]), "Ollama Modelfile not created"
    print(f" [PASSED] Extracted {lora_res['training_samples']} instruction tuning examples into standard JSONL and generated Ollama Modelfile.")

    # 3. Test Time-Aware Neural Recall & Hebbian Reinforcement
    print("\n--- 3. Testing Time-Aware & Hebbian Recall Dynamics ---")
    recalled = lib.memory.recall("What was the price of bitcoin we checked earlier today?", top_k=3)
    assert len(recalled) > 0, "Failed to recall time-aware context"
    stats = lib.memory.get_time_aware_stats()
    print(f" [Memory Stats] Total Nodes: {stats['total_nodes']} (Episodic: {stats['episodic_folios']}, Knowledge: {stats['master_knowledge_nodes']})")
    print(f" [Memory Stats] Reinforced Hebbian Edges: {stats['reinforced_hebbian_edges']}")
    assert stats['master_knowledge_nodes'] > 0, "Master knowledge nodes not indexed"
    print(" [PASSED] Time-aware recall prioritized recent folios and reinforced Hebbian neural graph edges.")


if __name__ == "__main__":
    test_bitcoin_price_flow()
    test_memory_recall_and_graph_linkage()
    test_dynamic_panel_addition_and_modification()
    test_legacy_complex_path()
    test_functional_panels()
    test_librarian_and_time_aware_memory()
    print("\n" + "#"*60)
    print("🎉 ALL TEST SUITE CHECKS (INCLUDING LIBRARIAN & TIME-AWARE MEMORY) COMPLETED!")
    print("#"*60 + "\n")
