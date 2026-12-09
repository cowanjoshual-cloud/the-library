from panels_v2 import ModelSelectionPanel, SearchPanel, PromptOptimizerPanel
from typing import Any, Dict

class WorkRouter:
    def __init__(self):
        # Standard functional panels
        self.panels = {
            "search": SearchPanel(),
            "optimizer": PromptOptimizerPanel()
        }
        # System-level panels
        self.sys_panels = {
            "model_checker": ModelSelectionPanel()
        }

    def route(self, intent: str, payload: Any) -> Dict[str, Any]:
        # Logic to determine next step
        if "search" in intent.lower():
            # Force validation before search
            verification = self.sys_panels["model_checker"].execute({"panel_name": "search"})
            print(f" [Router] Model Verification: {verification}")
            return self.panels["search"].execute({"query": payload})
        
        elif "optimize" in intent.lower():
            verification = self.sys_panels["model_checker"].execute({"panel_name": "optimizer"})
            print(f" [Router] Model Verification: {verification}")
            return self.panels["optimizer"].execute({"text": payload})

        else:
            return self.panels["search"].execute({"query": payload})
