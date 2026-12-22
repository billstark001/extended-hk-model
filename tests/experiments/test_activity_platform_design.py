"""The executable activity cohort preserves the main-scan scientific identities."""

import shutil
from math import prod
from pathlib import Path

import pandas as pd
import pytest

from common.io.json import fingerprint, read_json, sha
from experiments.paper.main_scan import design as main_scan
from experiments.paper.main_scan.activity_platform import design
from experiments.paper.main_scan.activity_platform.__main__ import main
from experiments.paper.main_scan.activity_platform.select import write_selection
from experiments.paper.protocols import TASKS, make_plan


def test_fresh_profile_covers_exact_slices_and_preserves_main_scan_seeds():
    tasks = design.historical_tasks()
    assert len(tasks) == prod(map(len, design.AXES.values())) == 1536
    parsed = [design.parse_run_name(task.UniqueName) for task in tasks]
    assert {row["p"] for row in parsed} == set(design.PS)
    assert {row["policy"] for row in parsed} == set(design.POLICIES)
    assert {row["history"] for row in parsed} == {0}
    pairs = {(row["alpha"], row["q"]) for row in parsed}
    assert pairs == {(a, a) for a in design.AXIS} | {(a, design.AXIS[7 - i]) for i, a in enumerate(design.AXIS)}
    plan = make_plan("activity_platform", seed_namespace="activity-contract")
    assert len(plan.tasks) == 1536
    assert TASKS.select("activity_platform")[0].statistics_mode == "gradation"
    selected = {task.id for task in plan.tasks}
    source = [task for task in main_scan.execution_tasks(seed_namespace="activity-contract") if task.id in selected]
    assert fingerprint(source) == fingerprint(plan.tasks)


def test_fresh_selection_is_source_only_and_portable(tmp_path, monkeypatch):
    tree = tmp_path / "first"
    csv = tree / "selection" / "runs.csv"
    roots = [("newbatch", tree / "native")]
    table = write_selection(roots, csv)
    assert len(table) == 1536
    assert not roots[0][1].exists()  # Declaring a cohort never opens raw archives.
    assert not table.run_path.map(lambda value: Path(value).is_absolute()).any()
    metadata = read_json(csv.with_suffix(".sources.json"))
    assert metadata["selection_sha256"] == sha(csv)
    assert all(not Path(key).is_absolute() for key in metadata["source_sha256"])
    relocated = tmp_path / "relocated"
    shutil.copytree(tree, relocated)
    monkeypatch.chdir(tmp_path)
    loaded = design.selection_csv(relocated / "selection" / "runs.csv")
    assert len(loaded) == len(table)
    assert all(Path(value).is_relative_to(relocated / "native") for value in loaded.run_path)
    assert sha(relocated / "selection" / "runs.csv") == metadata["selection_sha256"]
    pd.testing.assert_frame_equal(pd.read_csv(csv), pd.read_csv(relocated / "selection" / "runs.csv"))


def test_command_help_describes_the_complete_pipeline(capsys):
    main(["--help"])
    output = capsys.readouterr().out
    for command in (
        "select",
        "collect",
        "adopt",
        "aggregate",
        "analyze",
        "fixed-windows",
        "plot",
        "plot-plateaus",
        "plot-windows",
    ):
        assert command in output


def test_selection_beside_raw_tree_is_allowed_but_inside_it_is_protected(tmp_path):
    raw = tmp_path / "raw"
    write_selection([("batch", raw)], tmp_path / "selection.csv")
    with pytest.raises(ValueError, match="overlaps protected input"):
        write_selection([("batch", raw)], raw / "selection.csv")
