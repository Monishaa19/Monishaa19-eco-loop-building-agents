"""Closed-loop control: runner, baseline controller, and KPI metrics."""

from .closed_loop import BaselineController, run_closed_loop
from .metrics import compare, compute_kpis

__all__ = ["BaselineController", "run_closed_loop", "compare", "compute_kpis"]
