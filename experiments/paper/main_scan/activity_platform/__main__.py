"""Discover the activity collection, analysis and rendering commands."""

from __future__ import annotations

import argparse
import sys
from importlib import import_module

COMMANDS = {
    "select": "Declare the sixteen-pair cohort in fresh run roots",
    "collect": "Measure selected raw main-scan trajectories",
    "adopt": "Import an authenticated legacy or formal cache collection",
    "aggregate": "Summarize saved per-run counts and opinion activity",
    "analyze": "Measure initial plateau spans and algorithm contrasts",
    "fixed-windows": "Compare complete runs on five fixed intervals through update 128",
    "plot": "Render native-time activity curves from saved tables",
    "plot-plateaus": "Render a plateau-duration overview from diagnostics",
    "plot-windows": "Compare fixed-window activity across the two parameter slices",
}


def main(argv=None):
    """Dispatch one explicit workflow stage without opening data at import time."""
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS, help="; ".join(f"{k}: {v}" for k, v in COMMANDS.items()))
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return
    command = parser.parse_args(argv[:1]).command
    module = command.replace("-", "_")
    return import_module(f"experiments.paper.main_scan.activity_platform.{module}").main(argv[1:])


if __name__ == "__main__":
    main()
