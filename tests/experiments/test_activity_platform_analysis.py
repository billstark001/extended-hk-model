"""Activity windows compare identical time support and preserve joint R,V."""

import json

import numpy as np
import pandas as pd
import pytest

from common.io.json import atomic_json, sha
from common.plateau import PlateauRule
from ehk.analysis.activity import COLLECTION_SCHEMA, RUN_SCHEMA, write_run
from ehk.analysis.activity_platforms import bootstrap_contrasts, common_window, single_run_checks, window_arrays
from experiments.paper.main_scan.activity_platform.analyze import analyze_collection, read_runs


def _runs(values, count=3):
    return [({"name": f"run{i}", "q": 0.01, "nodes": 100}, np.asarray(values, float)) for i in range(count)]


def test_common_window_is_not_vetoed_by_a_later_excursion():
    a = np.tile([0.1, 0.01], (128, 1))
    a[40:48, 0] = 0.15
    a[32:, 1] = 0.005
    s, o = _runs(a), _runs(np.tile([0.1, 0.005], (128, 1)))
    common, individual = common_window(s, o, 0, 0.2)
    assert common["stop"] == 32 and common["clean_band"]
    assert not individual["StructureM9"]["R"]["clean_band"]
    assert window_arrays(s, 0, 32).shape == (3, 2)


def test_one_short_original_run_limits_both_algorithms():
    s = _runs(np.tile([0.1, 0.01], (128, 1))) + _runs(np.tile([0.1, 0.01], (56, 1)), 1)
    o = _runs(np.tile([0.1, 0.005], (128, 1)))
    window, _ = common_window(s, o, 0, 0.2)
    assert window["stop"] == 56 and window["right_censored"]
    with pytest.raises(ValueError, match="lost an original"):
        window_arrays(s, 0, 64)


def test_bootstrap_keeps_r_v_dependence_within_runs():
    # Every run in each algorithm has one R/V ratio despite varying amplitudes.
    s = np.array([[0.1, 0.01], [0.2, 0.02], [0.3, 0.03]])
    o = np.array([[0.1, 0.005], [0.3, 0.015], [0.5, 0.025]])
    rows = bootstrap_contrasts(s, o, np.random.default_rng(2), 300)
    f = rows[-1]
    assert f["ratio_O_over_S"] == pytest.approx(2)
    assert [f["low"], f["high"]] == pytest.approx([2, 2])
    assert f["bootstrap_valid"] == 300
    zero = bootstrap_contrasts(np.zeros((3, 2)), o, np.random.default_rng(1), 20)
    assert zero[-1]["ratio_O_over_S"] is None and zero[-1]["bootstrap_valid"] == 0


def test_single_run_rewiring_requires_observed_events_and_recorded_n():
    low = single_run_checks({"q": 0.005, "nodes": 100}, np.tile([0.001, 0.01], (512, 1)))
    assert all(r["status"] == "unresolved_event_resolution" for r in low if r["metric"] == "R")
    # At n=100,q=.01 the expected 100-event block requires 128 rounds.
    result = single_run_checks({"q": 0.01, "nodes": 100}, np.tile([0.01, 0.01], (512, 1)))
    first = result[0]
    assert first["block_width"] == 128 and first["reference_completed_events"] == 128


def _collection(root, *, fast=False):
    root.mkdir()
    rows = []
    for policy in ("StructureM9", "OpinionM9"):
        for i in range(2):
            identity = {
                "dataset": "fixture",
                "name": f"{policy}-{i}",
                "slice": "diagonal",
                "alpha": 0.05,
                "q": 0.05,
                "p": 0.0,
                "policy": policy,
            }
            path = root / f"{policy}-{i}.npz"
            completed = np.full(64, 10 + 10 * i, dtype=np.uint16)
            v = np.full(64, 0.01 if policy == "StructureM9" else 0.005)
            if fast:
                v[8:] *= 0.1
            meta = {"schema": RUN_SCHEMA, **identity, "nodes": 100, "T": 64, "horizon": 64, "observed_len": 64}
            write_run(path, completed, v, meta)
            rows.append(
                {
                    **identity,
                    "T": 64,
                    "horizon": 64,
                    "observed_len": 64,
                    "cache_path": path.name,
                    "cache_sha256": sha(path),
                }
            )
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    pd.DataFrame(rows).to_csv(root / "selection.csv", index=False)
    atomic_json(
        root / "collection_complete.json",
        {
            "schema": COLLECTION_SCHEMA,
            "selected": len(rows),
            "successful": len(rows),
            "failures": [],
            "manifest_sha256": sha(root / "manifest.csv"),
            "selection_sha256": sha(root / "selection.csv"),
        },
    )
    return root


def test_formal_cli_outputs_r_v_duration_and_factor_without_h_m(tmp_path):
    source = _collection(tmp_path / "collection")
    output = tmp_path / "analysis"
    receipt = analyze_collection(source, output, tolerances=(0.2,), burnins=(0,), bootstrap=50)
    assert receipt["runs"] == 4 and receipt["parameter_p_cells"] == 1
    assert receipt["metrics"] == ("R", "V")
    assert receipt["source_manifest"] == "../collection/manifest.csv"
    window = pd.read_csv(output / "common_platform_windows.csv").iloc[0]
    assert window.stop == 64 and window.right_censored
    coefficients = pd.read_csv(output / "platform_coefficients.csv")
    assert set(coefficients.metric) == {"R", "V"}
    assert coefficients[(coefficients.policy == "StructureM9") & (coefficients.metric == "R")]["mean"].iloc[
        0
    ] == pytest.approx(0.15)
    contrasts = pd.read_csv(output / "platform_algorithm_contrasts.csv")
    assert contrasts[contrasts.metric == "F_mean_R_over_mean_V"].ratio_O_over_S.iloc[0] == pytest.approx(2)
    stored = json.loads((output / "platform_coefficients_receipt.json").read_text())
    assert all(sha(output / name) == value for name, value in stored["output_sha256"].items())
    before = sha(source / "manifest.csv")
    with pytest.raises(ValueError, match="nonempty"):
        analyze_collection(source, output, bootstrap=10)
    assert sha(source / "manifest.csv") == before


def test_short_common_window_is_reported_without_a_factor(tmp_path):
    source = _collection(tmp_path / "collection", fast=True)
    output = tmp_path / "analysis"
    analyze_collection(source, output, tolerances=(0.2,), burnins=(0,), bootstrap=10, single_runs=False)
    windows = pd.read_csv(output / "common_platform_windows.csv")
    assert windows.iloc[0].status == "unresolved_or_short" and pd.isna(windows.iloc[0].stop)
    reference = pd.read_csv(output / "reference_platform_coefficients.csv")
    assert len(reference) == 1 and pd.isna(reference.F.iloc[0])


def test_nondefault_rule_changes_resolution_and_is_saved(tmp_path):
    source = _collection(tmp_path / "collection")
    output = tmp_path / "analysis"
    receipt = analyze_collection(
        source, output, tolerances=(0.1,), burnins=(4,), rule=PlateauRule(4, 3, 12), bootstrap=10, single_runs=False
    )
    assert receipt["rule"]["block_width"] == 4
    result = pd.read_csv(output / "mean_platform_diagnostics.csv")
    assert (result.block_width == 4).all() and (result.plateau_start == 4).all()


def test_node_count_comes_from_saved_metadata(tmp_path):
    source = _collection(tmp_path / "collection")
    rows = pd.read_csv(source / "manifest.csv")
    rows.cache_path = [str(source / p) for p in rows.cache_path]
    runs = read_runs(rows)
    assert runs[0][0]["nodes"] == 100
    np.testing.assert_array_equal(runs[0][1][:, 0], np.full(64, 0.1))
