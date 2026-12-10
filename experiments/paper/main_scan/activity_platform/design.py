"""The two eight-point main-scan slices and explicit historical source selection."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd

from common.io.references import resolve_path

AXIS = (0.005, 0.01, 0.03, 0.05, 0.1, 0.3, 0.5, 1.0)
PS = (0.0, 0.1, 0.25, 0.5)
POLICIES = ("StructureM9", "OpinionM9")
AXES = {
    "replicate": tuple(range(12)),
    "alpha_q": tuple((a, q) for i, a in enumerate(AXIS) for j, q in enumerate(AXIS) if i == j or i + j == 7),
    "repost": PS,
    "recommendation": ("st", "op0"),
}
NAME = re.compile(
    r"^s_grad_sim(?P<replicate>\d+)_rw(?P<rw>\d+)_dc(?P<dc>\d+)_rt(?P<rt>\d+)_(?P<policy>st|op0|op2|op6)$"
)


def _selected_name(name):
    parsed = parse_run_name(name)
    if parsed["history"] != 0:
        return False
    i, j = AXIS.index(parsed["alpha"]), AXIS.index(parsed["q"])
    return i == j or i + j == 7


def historical_tasks():
    """Retain original task names for exactly sixteen alpha/q pairs at k_h=0."""
    from experiments.paper.main_scan import design

    return [task for task in design.historical_tasks() if _selected_name(task.UniqueName)]


def execution_tasks(*, seed_namespace):
    """Filter main-scan execution tasks, preserving their independent seeded states."""
    from experiments.paper.main_scan import design

    return [task for task in design.execution_tasks(seed_namespace=seed_namespace) if _selected_name(task.id)]


def observation_horizon(alpha, q, *, minimum=128, maximum=4096, slow_units=16):
    """Round the nominal slow-clock horizon upward to a power of two, then cap."""
    if not 0 < alpha <= 1 or not 0 < q <= 1 or minimum < 1 or maximum < minimum or slow_units <= 0:
        raise ValueError("invalid activity horizon parameters")
    return min(maximum, 2 ** math.ceil(math.log2(max(minimum, slow_units / min(alpha, q)))))


def parse_run_name(name):
    """Decode original main-scan identity, retaining historical RNG seeds as unknown."""
    match = NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"unsupported original main-scan name: {name}")
    values = match.groupdict()
    i, j, rt = (int(values[field]) for field in ("dc", "rw", "rt"))
    if i not in range(8) or j not in range(8) or rt not in range(4):
        raise ValueError("name index outside main-scan axes")
    policy = values["policy"]
    return {
        "name": name,
        "replicate": int(values["replicate"]),
        "alpha": AXIS[i],
        "q": AXIS[j],
        "p": PS[rt],
        "policy": "StructureM9" if policy == "st" else "OpinionM9",
        "history": 0 if policy == "st" else int(policy[2:]),
    }


def declared_slice(alpha, q):
    if alpha not in AXIS or q not in AXIS:
        raise ValueError("parameters outside main-scan axes")
    i, j = AXIS.index(alpha), AXIS.index(q)
    if i == j:
        return "diagonal"
    if i + j == 7:
        return "antidiagonal"
    raise ValueError("parameters do not lie on a declared activity slice")


def validate_selection(rows):
    """Validate explicit selections without silently filling unavailable slots."""
    required = {"dataset", "name", "alpha", "q", "p", "policy", "history", "slice", "run_path"}
    if not len(rows) or not required.issubset(rows.columns) or rows.duplicated(["dataset", "name"]).any():
        raise ValueError("selection is empty, duplicated or missing required fields")
    for row in rows.to_dict("records"):
        if row["history"] != 0 or row["policy"] not in POLICIES or row["p"] not in PS:
            raise ValueError("activity slice requires k_h=0 and a declared algorithm/p")
        if row["slice"] != declared_slice(row["alpha"], row["q"]):
            raise ValueError("selection parameters disagree with declared slice")
        if any(part in {"", ".", ".."} or "/" in part or "\\" in part for part in (row["dataset"], row["name"])):
            raise ValueError("dataset and name must be safe path components")
    return rows.sort_values(["dataset", "name"]).reset_index(drop=True)


def selection_csv(path):
    """Read a user-selected fresh or historical cohort; resolve paths against CSV."""
    path = Path(path).resolve()
    rows = pd.read_csv(path)
    rows["run_path"] = [str(resolve_path(value, base=path.parent)) for value in rows.run_path]
    return validate_selection(rows)


def historical_selection(databases, raw_root, *, origins):
    """Select only authenticated complete scalar records from explicit databases."""
    from experiments.paper.main_scan.figure3 import read_scalar_statistics

    selected = []
    for record in read_scalar_statistics(databases, origins=origins):
        if record.post_retain_count != 0:
            continue
        parsed = parse_run_name(record.name)
        try:
            slice_name = declared_slice(parsed["alpha"], parsed["q"])
        except ValueError:
            continue
        if (record.decay, record.rewiring, record.repost_rate, record.recsys_type, record.post_retain_count) != (
            parsed["alpha"],
            parsed["q"],
            parsed["p"],
            parsed["policy"],
            parsed["history"],
        ):
            raise ValueError("name/statistics parameter mismatch")
        dataset = record.origin.removeprefix("original-")
        selected.append(
            {
                **parsed,
                "dataset": dataset,
                "slice": slice_name,
                "run_path": str(Path(raw_root) / dataset / "run" / record.name),
            }
        )
    rows = validate_selection(pd.DataFrame(selected))
    present = set(rows[["dataset", "name"]].itertuples(index=False, name=None))
    unavailable = []
    for origin in origins:
        dataset = origin.removeprefix("original-")
        for repeat in range(12):
            for i in range(8):
                for j in (i, 7 - i):
                    for rt in range(4):
                        for policy in ("st", "op0"):
                            name = f"s_grad_sim{repeat}_rw{j}_dc{i}_rt{rt}_{policy}"
                            if (dataset, name) not in present:
                                unavailable.append(
                                    {"dataset": dataset, "name": name, "reason": "no authenticated complete statistics"}
                                )
    return rows, unavailable
