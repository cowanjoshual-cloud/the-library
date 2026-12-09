from typing import Any, Dict, List
import os
import json

class ModelSelectionPanel:
    """Verifies and validates model paths from the registry."""
    def __init__(self, registry):
        self.registry = registry

    def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        panel_name = input_data.get("panel_name", "search")
        
        # Mapping panel IDs to their required capabilities for discovery
        capabilities_map = {
            "search_panel": "fast_inference",
            "prompt_optimizer": "reasoning",
            "library_core": "reasoning"
        }
        
        req = capabilities_map.get(panel_name, "general")
        best = self.registry.get_best_model(req)
        
        if best["path"] != "None":
            return {
                "origin": "model_selection_panel",
                "data": {
                    "model": best["name"],
                    "path": best["path"],
                    "status": "verified"
                }
            }
        else:
            return {"error": "No suitable model found in registry"}

class SearchPanel:
    def __init__(self, registry):
        self.registry = registry

    def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        query = input_data.get("query", "")
        # Retrieve the specific model this panel is authorized to use
        model = self.registry.get_best_model("fast_inference")
        
        print(f" [SearchPanel] Executing inference using: {model['name']}")
        return {
            "origin": "search_panel",
            "data": {"results": [f"Result from {model['name']} for query: {query}"]}
        }

class PromptOptimizerPanel:
    def __init__(self, registry):
        self.registry = registry

    def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        raw_text = input_data.get("text", "")
        model = self.registry.get_best_model("reasoning")
        
        print(f" [PromptOptimizer] Optimizing using: {model['name']}")
        return {
            "origin": "prompt_optimizer_panel",
            "data": {"optimized": f"OPTIMIZED_BY({model['name']})({raw_text})"}
        }
