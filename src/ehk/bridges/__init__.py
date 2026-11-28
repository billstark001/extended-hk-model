"""Public read-only bridge collection, window and episode analysis API."""

from .store import Reader, UnavailableProductError
from .statistics import Profile
from .episodes import analyze_window

__all__ = ["Reader", "UnavailableProductError", "Profile", "analyze_window"]
