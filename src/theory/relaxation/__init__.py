"""Matched finite-window estimates on the shared analysis clock."""

from .curves import align, analysis_grid, cumulative_area, forward_errors
from .decomposition import contrast, summarize

__all__ = ["align", "analysis_grid", "contrast", "cumulative_area", "forward_errors", "summarize"]
