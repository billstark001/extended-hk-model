"""Run the two Figure 1 examples and render them, or redraw a completed archive."""

from __future__ import annotations

import argparse
from pathlib import Path

from common.io.paths import reject_output_overlap
from common.runtime.concurrency import parse_concurrency
from experiments.paper.mechanisms.pathway_formation import figure1_design, plot_baseline
from experiments.paths import SMP_BINARY


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-dir", type=Path, help="Generate or resume the fixed pair here before plotting.")
    mode.add_argument("--from-archive", type=Path, help="Existing raw root with both completed runs. Never resume.")
    parser.add_argument("--output", required=True, type=Path, help="Figure directory. Derived data goes in ../derived.")
    parser.add_argument(
        "--smp-binary", type=Path, help="Simulator for --run-dir (default: configured SMP_BINARY_PATH)."
    )
    parser.add_argument("--concurrency", type=parse_concurrency, help="Simulation workers (default: 2).")
    args = parser.parse_args(argv)
    archive = args.from_archive is not None
    if archive and (args.smp_binary is not None or args.concurrency is not None):
        parser.error("--smp-binary and --concurrency only apply to --run-dir")
    root = (args.from_archive if archive else args.run_dir).expanduser().resolve()
    output = args.output.expanduser().resolve()
    # In a published dataset, the original figures and analysis sit beside runs/.
    protected = root.parent if (root.parent / "dataset.json").is_file() else root
    if not archive and (protected / "dataset.json").is_file():
        parser.error("use --from-archive for a registered dataset")
    reject_output_overlap(output, (protected,))
    reject_output_overlap(output.parent / "derived", (protected,))
    if not archive:
        status = figure1_design.run_figure1(
            root, args.smp_binary or SMP_BINARY.resolve(), concurrency=args.concurrency or 2
        )
        if status.state != "complete" or status.missing:
            return 1
    return plot_baseline.main(["--workspace", str(root), "--output", str(output), "--stage-events"])


if __name__ == "__main__":
    raise SystemExit(main())
