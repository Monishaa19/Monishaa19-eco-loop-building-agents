"""Model Context Protocol (MCP) server exposing the Eco-Loop agent tools.

Run standalone so any MCP-capable client (or the LLM) can call the tools over
the protocol::

    python -m src.mcp.server

This satisfies the "Implement an MCP Server" requirement. The *same*
:class:`~src.mcp.tools.ToolRegistry` backs both this server and the in-process
path used by the orchestrator, so behaviour is identical whether tools are
called over MCP or directly. If the optional ``mcp`` package is not installed,
this module still imports (the in-process registry is always available) and
prints install guidance when executed.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ..config import load_config
from .tools import ToolRegistry

try:  # optional dependency
    from mcp.server.fastmcp import FastMCP

    _MCP_AVAILABLE = True
except Exception:  # pragma: no cover
    FastMCP = None  # type: ignore
    _MCP_AVAILABLE = False


def build_server(cfg: Optional[Dict[str, Any]] = None):
    """Construct a FastMCP server wired to the ToolRegistry."""
    if not _MCP_AVAILABLE:
        raise RuntimeError(
            "The 'mcp' package is not installed. Install with `pip install mcp`, "
            "or use the in-process ToolRegistry (no MCP server needed)."
        )
    cfg = cfg or load_config()
    registry = ToolRegistry(cfg)
    mcp = FastMCP(cfg["mcp"]["server_name"])

    @mcp.tool()
    def get_targets() -> Dict[str, Any]:
        """Return comfort/energy targets the agent must respect."""
        return registry.get_targets()

    @mcp.tool()
    def evaluate_comfort(zone_temp_c: float) -> Dict[str, Any]:
        """Predict Fanger PMV/PPD for a zone air temperature."""
        return registry.evaluate_comfort(zone_temp_c)

    @mcp.tool()
    def recommend_ecm(state: Dict[str, Any]) -> Dict[str, Any]:
        """Expert-policy setpoint + ECM recommendation for the current state."""
        return registry.recommend_ecm(state)

    @mcp.tool()
    def validate_action(
        heating_setpoint_c: float,
        cooling_setpoint_c: float,
        lighting_fraction: float = 1.0,
        occupancy: int = 0,
    ) -> Dict[str, Any]:
        """Clamp a proposed action to safe limits and report corrections."""
        return registry.validate_action(
            heating_setpoint_c, cooling_setpoint_c, lighting_fraction, occupancy
        )

    return mcp


def main() -> None:
    if not _MCP_AVAILABLE:
        print(
            "[mcp] Optional 'mcp' package not installed.\n"
            "      The PoC runs fully without it via the in-process ToolRegistry.\n"
            "      To expose tools over MCP: pip install mcp"
        )
        return
    server = build_server()
    server.run()  # stdio transport by default


if __name__ == "__main__":
    main()
