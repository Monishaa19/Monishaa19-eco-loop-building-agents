"""Eco-Loop Building Agents.

An autonomous closed-loop building control PoC that pairs a physics-based
building energy simulation (EnergyPlus, with a self-contained fallback) with an
open-source LLM agent that reasons over live sensor data and injects optimal
setpoints back into the running simulation.
"""

__version__ = "1.0.0"
