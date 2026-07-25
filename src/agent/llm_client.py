"""Open-source LLM client (Ollama) with a robust, self-hosted-first design.

Talks to a locally served OSS model (Llama 3, Mistral, Qwen, ...) over the
Ollama HTTP API using JSON-mode output. Every call is wrapped with a latency
guard and JSON validation; on timeout, connection error or malformed output
the client returns ``None`` so the orchestrator can fall back to the
deterministic expert policy. This keeps the closed loop crash-proof over long
horizons (Evaluation Criterion #1: System Integration).
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Optional

import requests

from .prompts import SYSTEM_PROMPT, build_user_prompt


class LLMClient:
    """Thin, resilient wrapper around an Ollama-served OSS LLM."""

    def __init__(self, cfg: Dict[str, Any]):
        llm = cfg["llm"]
        self.base_url = llm["base_url"].rstrip("/")
        self.model = llm["model"]
        self.temperature = float(llm.get("temperature", 0.1))
        self.timeout = float(llm.get("timeout_seconds", 25))
        self.max_retries = int(llm.get("max_retries", 1))
        self._available: Optional[bool] = None

    # ------------------------------------------------------------------ #
    def is_available(self) -> bool:
        """Cheap health check; cached after first probe."""
        if self._available is not None:
            return self._available
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=3)
            self._available = r.status_code == 200
        except requests.RequestException:
            self._available = False
        return self._available

    # ------------------------------------------------------------------ #
    def decide(
        self, state: Dict[str, Any], tool_results: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Ask the LLM for a control action. Returns parsed dict or ``None``."""
        if not self.is_available():
            return None

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(state, tool_results)},
        ]
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": "json",          # force structured output
            "options": {"temperature": self.temperature},
        }

        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(
                    f"{self.base_url}/api/chat", json=body, timeout=self.timeout
                )
                resp.raise_for_status()
                content = resp.json()["message"]["content"]
                parsed = self._parse(content)
                if parsed is not None:
                    return parsed
            except (requests.RequestException, KeyError, ValueError):
                if attempt >= self.max_retries:
                    return None
                time.sleep(0.5)
        return None

    # ------------------------------------------------------------------ #
    @staticmethod
    def _parse(content: str) -> Optional[Dict[str, Any]]:
        """Parse and minimally validate the model's JSON reply."""
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            # Some models wrap JSON in prose; grab the outermost object.
            start, end = content.find("{"), content.rfind("}")
            if start == -1 or end == -1:
                return None
            try:
                data = json.loads(content[start : end + 1])
            except json.JSONDecodeError:
                return None
        if not isinstance(data, dict):
            return None
        if "heating_setpoint_c" not in data or "cooling_setpoint_c" not in data:
            return None
        return data
