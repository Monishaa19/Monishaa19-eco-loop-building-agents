"""Configuration loader.

Reads ``config/settings.yaml`` into a plain dict and resolves project-relative
paths to absolute ones so the PoC can be launched from any working directory.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Dict

import yaml

# Project root = parent of the ``src`` package directory.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "settings.yaml")


@lru_cache(maxsize=4)
def load_config(path: str = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """Load and lightly normalise the YAML configuration."""
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    # Resolve output paths to absolute locations rooted at the project.
    out = cfg.setdefault("output", {})
    out["results_dir"] = _abspath(out.get("results_dir", "results"))
    out["runtime_idf_dir"] = _abspath(out.get("runtime_idf_dir", "models/runtime"))
    out["baseline_idf"] = _abspath(out.get("baseline_idf", "models/baseline.idf"))

    os.makedirs(out["results_dir"], exist_ok=True)
    os.makedirs(out["runtime_idf_dir"], exist_ok=True)
    return cfg


def _abspath(rel: str) -> str:
    return rel if os.path.isabs(rel) else os.path.join(PROJECT_ROOT, rel)
