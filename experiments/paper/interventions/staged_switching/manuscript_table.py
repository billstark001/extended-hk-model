"""Export the five-condition staged sensitivity table from canonical analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common.io.json import atomic_json, sha
from common.io.latex import RawLatex, fixed, integer, write_tabular
from common.io.references import portable_path
from ehk.analysis.storage import read_table, table_fingerprint
from experiments.paper.interventions.staged_switching import design

STEM = "staged_sensitivity"
CONDITIONS = ((.45, 0), (.35, 0), (.55, 0), (.45, 2), (.45, 6))
CONTRASTS = (("early", "switch", "hold", "early_switch"),
             ("middle", "switch", "hold", "middle_switch"),
             ("late", "switch", "hold", "late_switch"),
             ("late", "bridge", "switch", "bridge"),
             ("late", "hide_reposts", "switch", "hide_reposts"))


def sensitivity_from_runs(runs: pd.DataFrame) -> list[dict]:
    """Recompute paired endpoint means on the saved 512-step branches."""
    required = {"task_id", "sensitivity", "epsilon", "history", "influence", "rewiring", "repost",
                "stage", "arm", "start_step", "end_step", "reference_steps", "start_separation",
                "start_excess", "end_separation"}
    if not required <= set(runs):
        raise ValueError(f"staged observations omit {sorted(required - set(runs))}")
    if runs.duplicated(["task_id", "stage", "arm"]).any() or runs.task_id.nunique() != 496:
        raise ValueError("staged table requires 496 distinct tasks without duplicate branches")
    if set(runs.stage) != set(design.STAGES) or not runs.groupby("task_id").stage.nunique().eq(3).all():
        raise ValueError("staged table requires every early, middle and late checkpoint")
    for (_, stage), branches in runs.groupby(["task_id", "stage"]):
        expected = {"hold", "switch"}
        if stage == "late":
            expected.add("bridge")
            if branches.repost.iloc[0] > 0:
                expected.add("hide_reposts")
        if set(branches.arm) != expected:
            raise ValueError("staged table requires the complete planned branches at every checkpoint")
    if not runs.reference_steps.eq(2048).all() or not (runs.end_step - runs.start_step).eq(design.FOLLOWUP).all():
        raise ValueError("staged table requires 2048-step references and 512-step branch windows")
    if not np.isfinite(runs[["start_separation", "start_excess", "end_separation"]].to_numpy(float)).all():
        raise ValueError("staged endpoint measurements must be finite")
    selected = runs[runs.influence.eq(.05) & runs.rewiring.eq(.05) & runs.repost.eq(.1)]
    if set(selected[["epsilon", "history"]].itertuples(index=False, name=None)) != set(CONDITIONS):
        raise ValueError("staged table requires all five central confidence/history conditions")
    result = []
    for epsilon, history in CONDITIONS:
        sample = selected[selected.epsilon.eq(epsilon) & selected.history.eq(history)]
        row = dict(epsilon=epsilon, history=history)
        for stage, arm, control, key in CONTRASTS:
            phase = sample[sample.stage.eq(stage)]
            left = phase[phase.arm.eq(arm)].set_index("task_id")
            right = phase[phase.arm.eq(control)].set_index("task_id")
            if len(left) != 16 or set(left.index) != set(right.index):
                raise ValueError(f"{epsilon}/{history}/{key} requires 16 matched branch pairs")
            right = right.loc[left.index]
            for field in ("start_step", "start_separation", "start_excess"):
                if not left[field].eq(right[field]).all():
                    raise ValueError(f"paired branches differ at their checkpoint: {field}")
            values = left.end_separation - right.end_separation
            row[key] = dict(n=len(values), mean=float(values.mean()))
        result.append(row)
    return result


def sensitivity_rows(summary: list[dict]) -> list[list[object]]:
    """Format the paired mean contrasts without adjusting observations."""
    if len(summary) != len(CONDITIONS):
        raise ValueError("staged sensitivity summary must contain exactly five conditions")
    indexed = {(row["epsilon"], row["history"]): row for row in summary}
    if len(indexed) != len(summary) or set(indexed) != set(CONDITIONS):
        raise ValueError("staged sensitivity conditions are missing, duplicated or unexpected")
    rows = []
    for epsilon, history in CONDITIONS:
        row = indexed[epsilon, history]
        values = []
        for _, _, _, key in CONTRASTS:
            estimate = row[key]
            if estimate["n"] != 16:
                raise ValueError("each staged contrast requires 16 paired tasks")
            values.append(RawLatex(f"${fixed(estimate['mean'], 4)}$"))
        rows.append([fixed(epsilon, 2), integer(history), *values])
    return rows


def write_sensitivity_table(summary: list[dict], output: Path, *, sources: dict) -> Path:
    destination = write_tabular(
        Path(output) / f"{STEM}.tex",
        headers=[RawLatex(r"$\epsilon$"), RawLatex(r"$k_h$"), "Early switch", "Middle switch",
                 "Late switch", "Late bridge", "Late hide-reposts"],
        rows=sensitivity_rows(summary), alignment="rrrrrrr",
    )
    atomic_json(Path(output) / f"{STEM}.sources.json", dict(
        reference_schema=2, source=sources, renderer_sha256=sha(__file__), table_sha256=sha(destination),
        parameter_setting=dict(influence=.05, rewiring=.05, repost=.1), paired_tasks_per_condition=16,
    ))
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, required=True,
                        help="Canonical staged analysis directory containing analysis.sqlite")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    runs = read_table(args.analysis, "runs.csv.gz")
    summary = sensitivity_from_runs(runs)
    provenance = dict(operation="reaggregate paired saved endpoint observations; no simulation or remeasurement",
                      analysis=portable_path(args.analysis, base=args.output), table="runs.csv.gz",
                      table_fingerprint=table_fingerprint(args.analysis, "runs.csv.gz"))
    print(write_sensitivity_table(summary, args.output, sources=provenance))


if __name__ == "__main__":
    main()
