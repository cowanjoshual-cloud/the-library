import os
import json
from typing import List, Dict, Any

class ModelDiscovery:
    """Dynamically discovers all available models in the Hermes environment."""
    def __init__(self, model_dir: str = "/home/josh/.hermes/models/"):
        self.model_dir = model_dir

    def discover_all(self) -> List[Dict[str, Any]]:
        models = []
        if not os.path.exists(self.model_dir):
            return models

        # Scan for GGUF assets
        for root, dirs, files in os.walk(self.model_dir):
            for file in files:
                if file.endswith(".gguf"):
                    full_path = os.path.join(root, file)
                    models.append({
                        "name": file,
                        "path": full_path,
                        "type": "gguf",
                        "metadata": self._extract_metadata(file)
                    })
        return models

    def _extract_metadata(self, filename: str) -> Dict[str, str]:
        # Basic heuristic for extraction from filename
        meta = {}
        if "Qwen" in filename: meta["family"] = "Qwen"
        if "Flash" in filename: meta["speed"] = "high"
        if "IQ4_XS" in filename: meta["quant"] = "IQ4_XS"
        return meta

    def get_registry(self) -> Dict[str, List[Dict[str, Any]]]:
        # Organizes models by family/type for easier routing
        all_models = self.discover_all()
        registry = {}
        for m in all_models:
            key = m["metadata"].get("family", "general")
            if key not in registry: registry[key] = []
            registry[key].append(m)
        return registry
