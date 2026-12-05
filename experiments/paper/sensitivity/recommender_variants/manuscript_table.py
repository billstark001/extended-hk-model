"""Export the nine-arm, fixed-2048-step endpoint table from saved observations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common.io.json import atomic_json, sha
from common.io.latex import RawLatex, fixed, integer, write_tabular
from common.io.references import portable_path, resolve_path
from experiments.paper.sensitivity.recommender_variants import historical_design as design

STEM = "recommender_variants_endpoints"
ARMS = (
    "Opinion",
    "OpinionM9",
    "OpinionRandomZeta1Noise0",
    "OpinionRandomZeta4Noise0",
    "OpinionRandom",
    "OpinionRandomZeta4Noise2",
    "Structure",
    "StructureM9",
    "StructureRandom",
)
COORDINATES = ("sensitivity", "epsilon", "history", "influence", "rewiring", "repost")


def endpoint_rows(runs: pd.DataFrame) -> list[list[object]]:
    """Keep the 432-state endpoints and 48-state balanced pathway counts separate."""
    required = {
        "task_id",
        *COORDINATES,
        "stage",
        "arm",
        "start_step",
        "end_step",
        "end_separation",
        "end_excess",
        "outcome",
        "pathway",
        "zeta",
        "score_noise",
    }
    if not required <= set(runs):
        raise ValueError(f"endpoint observations omit {sorted(required - set(runs))}")
    if set(runs.arm) != set(ARMS) or runs.duplicated(["task_id", "arm"]).any():
        raise ValueError("endpoint table requires exactly the historical nine arms per task")
    if set(runs.stage) != {"full"} or not runs.start_step.eq(0).all() or not runs.end_step.eq(2048).all():
        raise ValueError("endpoint table requires the fixed 2048-step full-trajectory design")
    if runs.task_id.nunique() != 496 or not runs.groupby("task_id").size().eq(9).all():
        raise ValueError("endpoint table requires all 496 matched nine-arm tasks")
    if not runs.groupby("task_id")[list(COORDINATES)].nunique(dropna=False).eq(1).all().all():
        raise ValueError("arms in a task have different parameter coordinates")
    expected = {("core", 0.45, 0, a, q, p) for a, q in design.SETTINGS for p in design.POSTS}
    expected |= {(axis, epsilon, history, 0.05, 0.05, 0.1) for axis, epsilon, history in design.SENSITIVITIES}
    observed = set(runs[list(COORDINATES)].itertuples(index=False, name=None))
    if observed != expected or not runs.groupby([*COORDINATES, "arm"]).task_id.nunique().eq(16).all():
        raise ValueError("endpoint table requires the complete historical grid, with 16 repeats per cell")
    if not np.isfinite(runs[["end_separation", "end_excess"]].to_numpy(float)).all():
        raise ValueError("endpoint measurements must be finite")
    core = runs[runs.sensitivity.eq("core")]
    balanced = core[core.influence.eq(0.05) & core.rewiring.eq(0.05)]
    if not set(balanced.pathway) <= {"PbS", "SbP", "simultaneous"}:
        raise ValueError("balanced pathways contain categories beyond the table's stated remainder")
    rows = []
    for arm in ARMS:
        endpoints, pathways = core[core.arm.eq(arm)], balanced[balanced.arm.eq(arm)]
        if len(endpoints) != 432 or len(pathways) != 48:
            raise ValueError("endpoint and balanced-pathway denominators must be 432 and 48")
        weighted = arm.startswith("OpinionRandom")
        zeta = noise = "--"
        if weighted:
            if endpoints.zeta.nunique(dropna=False) != 1 or endpoints.score_noise.nunique(dropna=False) != 1:
                raise ValueError("weighted arm has inconsistent recorded concentration/noise")
            recorded = float(endpoints.zeta.iloc[0]), float(endpoints.score_noise.iloc[0])
            expected_factors = {
                "OpinionRandomZeta1Noise0": (1, 0),
                "OpinionRandomZeta4Noise0": (4, 0),
                "OpinionRandom": (1, 2),
                "OpinionRandomZeta4Noise2": (4, 2),
            }
            if recorded != expected_factors[arm]:
                raise ValueError("weighted factors differ from the historical 2-by-2 design")
            zeta, noise = integer(recorded[0]), integer(recorded[1])
        rows.append(
            [
                "OpinionRandom" if weighted else arm,
                zeta,
                noise,
                fixed(float(endpoints.end_separation.mean()), 3),
                fixed(float(endpoints.end_excess.mean()), 3),
                integer(int(endpoints.outcome.eq("consensus").sum())),
                integer(int(pathways.pathway.eq("PbS").sum())),
                integer(int(pathways.pathway.eq("SbP").sum())),
            ]
        )
    return rows


def write_endpoint_table(runs: pd.DataFrame, output: Path, *, sources: dict | None = None) -> Path:
    destination = write_tabular(
        Path(output) / f"{STEM}.tex",
        headers=[
            "Policy",
            RawLatex(r"$\zeta$"),
            RawLatex(r"$\sigma$"),
            RawLatex(r"Mean $P$"),
            RawLatex(r"Mean $E$"),
            "Consensus",
            "PbS",
            "SbP",
        ],
        rows=endpoint_rows(runs),
        alignment="lrrrrrrr",
    )
    atomic_json(
        Path(output) / f"{STEM}.sources.json",
        dict(
            operation="aggregate saved nine-arm endpoint measurements; no simulation or remeasurement",
            endpoint_states_per_arm=432,
            balanced_pathway_states_per_arm=48,
            fixed_horizon=2048,
            path_schema=2,
            path_base="manifest",
            source=sources or {},
            renderer_sha256=sha(__file__),
            table_sha256=sha(destination),
        ),
    )
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-csv", type=Path, required=True, help="Explicit saved runs.csv or runs.csv.gz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    source = resolve_path(args.runs_csv, base=Path.cwd())
    runs = pd.read_csv(source)
    result = write_endpoint_table(
        runs,
        args.output,
        sources={"runs_csv": portable_path(source, base=args.output), "path_base": "manifest", "sha256": sha(source)},
    )
    print(result)


if __name__ == "__main__":
    main()
