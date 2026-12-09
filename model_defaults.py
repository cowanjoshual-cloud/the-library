"""Model discovery and role-mapping utilities for The Library agent."""

import json
import os
import urllib.request
from typing import List, Optional

# Module-level cache so Ollama isn't queried on every function call.
_cache: dict = {}

_ROLES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "model_roles.json")


def default_model(refresh: bool = False) -> Optional[str]:
    """Auto-detect and cache the first non-embedding model from Ollama.

    Args:
        refresh: If True, bypasses the cache and re-queries Ollama.

    Returns:
        The model name string, or None if Ollama is unreachable.
    """
    if not refresh and _cache.get("default_model"):
        return _cache["default_model"]
    name = None
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read())
        for m in data.get("models", []):
            candidate = m["name"]
            if "embed" not in candidate.lower() and "bge" not in candidate.lower():
                name = candidate
                break
    except Exception:
        pass
    _cache["default_model"] = name
    return name


def role_model(role: str) -> Optional[str]:
    """Return the model assigned to a *role* (router/synthesis/code/universal).

    Config-driven via config/model_roles.json. Falls back to the universal role,
    then whatever Ollama has available.
    """
    roles: dict = {}
    try:
        with open(_ROLES_PATH) as fh:
            roles = json.load(fh)
    except Exception:
        roles = {}
    name = roles.get(role)
    if not name and role != "universal":
        name = roles.get("universal")
    return name or default_model()


def list_models() -> List[str]:
    """Return all non-embedding model names currently available in Ollama."""
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read())
        return [
            m["name"]
            for m in data.get("models", [])
            if "embed" not in m["name"].lower() and "bge" not in m["name"].lower()
        ]
    except Exception:
        return []
