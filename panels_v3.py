from typing import Any, Dict, List
from gateway import ToolGateway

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
    def __init__(self, registry, gateway: ToolGateway):
        self.registry = registry
        self.gateway = gateway

    def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        query = input_data.get("query", "")
        model = self.registry.get_best_model("fast_inference")
        
        result = self.gateway.execute(
            panel_id="search_panel",
            action="web_search",
            params={"query": query}
        )
        
        return {
            "origin": "search_panel",
            "data": result
        }

class PromptOptimizerPanel:
    def __init__(self, registry, gateway: ToolGateway):
        self.registry = registry
        self.gateway = gateway

    def execute(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        raw_text = input_data.get("text", "")
        model = self.registry.get_best_model("reasoning")
        
        result = self.gateway.execute(
            panel_id="prompt_optimizer",
            action="text_analyze",
            params={"text": raw_text}
        )
        
        return {
            "origin": "prompt_optimizer_panel",
            "data": result
        }
