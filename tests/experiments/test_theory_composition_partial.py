"""Partial runs and repeated microscopic evidence compose without extra samples."""

import shutil

import pytest

from common.io.records import read_record, write_record
from experiments.paper_theory.evidence.analyze import analyze
from experiments.paper_theory.evidence.bundle import Bundle, export_raw
from tests.experiments.test_theory_composition import source, table_rows


@pytest.mark.parametrize("first_completed_kind", ["micro", "pair"])
def test_complementary_partial_batches_complete_the_same_plan_in_either_order(tmp_path, first_completed_kind):
    original, tasks = source(tmp_path, "original", ["micro", "pair"])
    first, second = tmp_path / "a_partial", tmp_path / "z_partial"
    shutil.copytree(original, first)
    shutil.copytree(original, second)
    for task in tasks:
        missing_from = second if task["kind"] == first_completed_kind else first
        (missing_from / task["kind"] / "raw" / (task["id"] + ".msgpack.lz4")).unlink()
    snapshots = []
    for index, inputs in enumerate(([str(first), str(second)], [str(second), str(first)])):
        output = tmp_path / f"composed_{index}"
        report = analyze(output=output, sources=inputs)
        assert report["planned"] == report["completed"] == 2
        assert report["micro"] == report["pair"] == report["matched_comparisons"] == 1
        with Bundle(output) as bundle:
            assert set(bundle.manifest["records"]) == {task["id"] for task in tasks}
            snapshots.append(bundle.plan["plan_fingerprint"])
    assert snapshots[0] == snapshots[1]


def test_raw_and_portable_micro_copies_ignore_old_pair_metadata(tmp_path):
    original, micros = source(tmp_path, "legacy", ["micro"], legacy=True)
    portable = tmp_path / "portable"
    export_raw(original, portable)
    task = micros[0]
    path = original / "micro" / "raw" / (task["id"] + ".msgpack.lz4")
    record = read_record(path)
    record["result"]["pair"]["diagnostics"]["elapsed_seconds"] = 99.0
    write_record(path, record["task"], record["result"])
    prediction, _ = source(tmp_path, "new_pair", ["pair"])
    output = tmp_path / "analysis"
    report = analyze(output=output, sources=[f"micro={original}", f"micro={portable}", f"pair={prediction}"])
    assert report["micro"] == report["pair"] == report["matched_comparisons"] == 1
    with Bundle(output) as bundle:
        comparisons = [t for t in bundle.analysis_tasks().values() if t.get("comparison")]
        assert len(comparisons) == 1
        assert len(bundle.record(comparisons[0], fields=False)["result"]["frames"]) > 1


def test_old_coupled_and_new_independent_ids_do_not_duplicate_one_microscopic_process(tmp_path):
    old, old_tasks = source(tmp_path, "legacy", ["micro"], legacy=True)
    fresh, fresh_tasks = source(tmp_path, "fresh_micro", ["micro"])
    assert old_tasks[0]["id"] != fresh_tasks[0]["id"]
    prediction, _ = source(tmp_path, "pair", ["pair"])
    output = tmp_path / "analysis"
    report = analyze(output=output, sources=[f"micro={old}", f"micro={fresh}", f"pair={prediction}"])
    assert report["micro"] == 2 and report["matched_comparisons"] == 1
    with Bundle(output) as bundle:
        views = [task for task in bundle.analysis_tasks().values() if task.get("comparison")]
        assert len(views) == 1
        record = bundle.record(views[0], fields=False)
    assert record["result"]["initial_hash"] == f"n{fresh_tasks[0]['parameters']['population']}_i{fresh_tasks[0]['initial_seed']}"
    conditional = table_rows(output, "conditional_means")
    assert conditional and {int(row["processes"]) for row in conditional} == {1}
