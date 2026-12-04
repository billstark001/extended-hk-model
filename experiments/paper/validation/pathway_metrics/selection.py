"""Generate the complete 512-path threshold-audit cohort from the main-scan design."""

from __future__ import annotations

import argparse
from pathlib import Path

from common.experiments.plans import freeze_manifest
from experiments.paper.main_scan.design import AXES, INFLUENCE_AXIS, REPOST_AXIS, REWIRING_AXIS, historical_tasks


def selection(origin: str, analysis_id: str, *, replicate: int = 0):
    """Select one prespecified repeat per cell, with no observations or outcomes."""
    if not origin or not analysis_id:
        raise ValueError("origin and analysis ID must be explicit and nonempty")
    if isinstance(replicate, bool) or replicate not in AXES["replicate"]:
        raise ValueError("replicate must be a declared main-scan repeat in 0..11")
    prefix = f"s_grad_sim{replicate}_"
    tasks = [
        dict(origin=origin, name=metadata.UniqueName)
        for metadata in historical_tasks()
        if metadata.UniqueName.startswith(prefix)
        and metadata.PostRetainCount == 0
        and metadata.RecsysFactoryType in ("StructureM9", "OpinionM9")
    ]
    if len(tasks) != 512 or len({row["name"] for row in tasks}) != 512:
        raise ValueError("main-scan source no longer supplies the complete 512-path design")
    return dict(
        schema=1,
        scope="complete prespecified main-scan grid; one repeat per cell; no outcome selection",
        source_design="experiments.paper.main_scan.design",
        replicate=replicate,
        design=dict(
            analysis_id=analysis_id,
            alpha_axis=list(INFLUENCE_AXIS),
            q_axis=list(REWIRING_AXIS),
            p_axis=list(REPOST_AXIS),
            algorithms=["StructureM9", "OpinionM9"],
            post_retain_count=0,
            pe_observation_interval=16,
            reference_pe_thresholds=dict(P=0.4, E=0.1),
        ),
        tasks=tasks,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--analysis-id", required=True)
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = selection(args.origin, args.analysis_id, replicate=args.replicate)
    freeze_manifest(args.output, result)
    print(f"Frozen {len(result['tasks'])} prespecified paths: {args.output}")
    return result


if __name__ == "__main__":
    main()
