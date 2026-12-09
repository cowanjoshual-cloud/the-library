from typing import List, Dict, Any
import os
import json

class TrainingDataExtractor:
    """Extracts high-value memory clusters for LoRA training."""
    def __init__(self, memory_nodes: List[Dict[str, Any]]):
        self.nodes = memory_nodes

    def extract_cluster(self, tag: str) -> List[str]:
        """
        Extracts content based on intent tags (e.g., 'code', 'creative').
        In a real system, this would use semantic similarity.
        """
        extracted = []
        for node in self.nodes:
            # Simple keyword mapping for now
            content = node["content"].lower()
            if tag == "code" and any(kw in content for kw in ["python", "function", "class", "import"]):
                extracted.append(node["content"])
            elif tag == "legal" and any(kw in content for kw in ["law", "court", "contract"]):
                extracted.append(node["content"])
            else:
                extracted.append(node["content"])
        return extracted

    def save_dataset(self, tag: str, path: str):
        """Saves a set of memories to a JSON file for training."""
        data = self.extract_cluster(tag)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Saved {len(data)} memories for cluster '{tag}' to {path}")
