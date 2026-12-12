from typing import Any, Dict, List, Optional
import os
import json
import urllib.request
from model_defaults import compatible_api_key, compatible_base_url

class ModelRegistry:
    """Dynamic registry for Ollama, configured OpenAI-compatible providers, and local GGUFs."""
    def __init__(self, ollama_url: str = "http://localhost:11434"):
        self.ollama_url = ollama_url
        self.models: List[Dict[str, Any]] = []
        self.load_models()

    def load_models(self):
        self.models = []
        
        # 1. Discover Ollama models
        try:
            req = urllib.request.Request(f"{self.ollama_url}/api/tags")
            with urllib.request.urlopen(req, timeout=5) as r:
                data = json.loads(r.read())
            for m in data.get("models", []):
                name = m.get("name", "")
                details = m.get("details", {})
                param_size = details.get("parameter_size", "")
                quant = details.get("quantization_level", "")
                ctx_len = details.get("context_length", 262144)
                size_gb = round(m.get("size", 0) / (1024**3), 2)
                caps = self._infer_ollama_capabilities(name, param_size, details.get("families", []))
                
                self.models.append({
                    "name": name,
                    "source": "ollama",
                    "path": f"ollama://{name}",
                    "parameter_size": param_size,
                    "quantization": quant,
                    "native_context": ctx_len,
                    "size_gb": size_gb,
                    "capabilities": caps,
                    "details": details
                })
        except Exception as e:
            print(f" [ModelRegistry] Warning: Could not reach Ollama at {self.ollama_url}: {e}")

        # 2. Discover explicitly configured OpenAI-compatible models.
        compatible_base = compatible_base_url()
        if compatible_base:
            headers = {}
            api_key = compatible_api_key()
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            try:
                req = urllib.request.Request(f"{compatible_base}/models", headers=headers)
                with urllib.request.urlopen(req, timeout=5) as response:
                    data = json.loads(response.read().decode("utf-8"))
                for item in data.get("data", data.get("models", [])):
                    name = str(item.get("id") or item.get("name") or "").strip()
                    if not name or any(m["name"] == name and m.get("source") == "openai_compatible" for m in self.models):
                        continue
                    self.models.append({
                        "name": name,
                        "source": "openai_compatible",
                        "path": f"{compatible_base}/models",
                        "capabilities": self._infer_ollama_capabilities(name, "", []),
                        "details": item,
                    })
            except Exception as exc:
                print(f" [ModelRegistry] Warning: Could not reach configured OpenAI-compatible provider: {exc}")

        # 3. Discover local GGUF models in Hermes directory
        model_dir = "/home/josh/.hermes/models/"
        if os.path.exists(model_dir):
            for root, _, files in os.walk(model_dir):
                for file in files:
                    if file.endswith(".gguf"):
                        full_path = os.path.join(root, file)
                        self.models.append({
                            "name": file,
                            "source": "local_gguf",
                            "path": full_path,
                            "capabilities": self._infer_gguf_capabilities(file)
                        })

    def _infer_ollama_capabilities(self, name: str, param_size: str, families: List[str]) -> List[str]:
        caps = ["general"]
        lower = name.lower()
        if "embed" in lower or "bge" in lower:
            return ["embedding"]
        if "lfm" in lower or "flash" in lower or "1." in param_size:
            caps.extend(["fast_inference", "routing", "distillation"])
        if "orca" in lower or "qwen" in lower or "27" in param_size or "70" in param_size:
            caps.extend(["reasoning", "synthesis", "code", "deep_analysis"])
        if "vision" in lower or "vl" in lower:
            caps.append("vision")
        return list(set(caps))

    def _infer_gguf_capabilities(self, filename: str) -> List[str]:
        caps = []
        if "Flash" in filename: caps.append("fast_inference")
        if "Qwen" in filename: caps.append("reasoning")
        if "IQ4" in filename: caps.append("balanced")
        if "mmproj" in filename: caps.append("vision")
        return caps if caps else ["general"]

    def get_model(self, name: str) -> Optional[Dict[str, Any]]:
        for m in self.models:
            if m["name"] == name:
                return m
        return None

    def get_best_model(self, requirement: str) -> Dict[str, Any]:
        for m in self.models:
            if requirement in m.get("capabilities", []):
                return m
        return self.models[0] if self.models else {"name": "unknown", "path": "unknown", "capabilities": []}

    def list_all(self) -> List[Dict[str, Any]]:
        return self.models

    def list_names(self) -> List[str]:
        """Returns all model names as a simple list (useful for dropdowns)."""
        return [m["name"] for m in self.models]

    def refresh(self) -> "ModelRegistry":
        """Re-scans Ollama and local GGUF models. Returns self for chaining."""
        self.load_models()
        return self
