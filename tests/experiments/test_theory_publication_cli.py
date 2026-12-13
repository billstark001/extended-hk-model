"""Publication selection remains offline and keeps direct observation receipts."""

import json

import matplotlib

matplotlib.use("Agg")

import numpy as np

from common.experiments.plans import freeze_plan
from common.io.records import read_record, write_record
from experiments.paper_theory.__main__ import main
from experiments.paper_theory.evidence.analyze import analyze
from experiments.paper_theory.evidence.bundle import Bundle, export_raw
from experiments.paper_theory.evidence.design import design
from experiments.paper_theory.evidence.figures import Analysis
from experiments.paper_theory.evidence.main_design import StudyDesign, StudySettings
from experiments.paper_theory.evidence.publication import parse_parameters
from experiments.paper_theory.evidence.selection import ExperimentSelection, apply_selection
from tests.experiments.test_theory_composition import source
from tests.experiments.test_theory_named_tasks import synthetic_records


def test_explicit_publication_layout_selects_one_rule_without_running_a_solver(tmp_path, monkeypatch):
    plan = design("smoke_recommendation", selection=ExperimentSelection(
        parts=("measure",), parameters={"horizon": .08},
        where={"recommender": ("random",), "ratio": (.25, 2.)},
    ))
    raw, bundle, output = (tmp_path / name for name in ("raw", "bundle", "figures"))
    freeze_plan(raw / "plan.json", plan)
    synthetic_records(raw, plan)
    analyze(raw, bundle)
    before = (raw / "plan.json").read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("offline publication plotting executed a scientific solver")

    monkeypatch.setattr("common.runtime.process.run_binary", forbidden)
    monkeypatch.setattr("common.runtime.process.run_jsonl", forbidden)
    main(["plot", "--run-dir", str(bundle), "--output-dir", str(output),
          "--figure", "recommendation", "--plot-set", 'dynamics="hk"'])
    manifest = json.loads((bundle / "figure_manifest.json").read_text())
    assert (output / "recommendation.pdf").is_file()
    assert not list(output.glob("energy_*.pdf"))
    assert manifest["layouts"]["recommendation"]["parameters"]["dynamics"] == "hk"
    assert manifest["font"]["font.serif"][0] == "STIXGeneral"
    assert manifest["inputs"]
    assert (raw / "plan.json").read_bytes() == before
    assert parse_parameters(['initial_specification="law-a"', "bins=241"]) == {
        "initial_specification": "law-a", "bins": 241,
    }


def test_general_energy_only_publication_retains_its_direct_csv_input_hashes(tmp_path):
    raw, _ = source(tmp_path, "micro", ["micro"])
    bundle, output = tmp_path / "bundle", tmp_path / "figures"
    analyze(raw, bundle)
    main(["plot", "--run-dir", str(bundle), "--output-dir", str(output)])
    manifest = json.loads((bundle / "figure_manifest.json").read_text())
    assert not manifest["layouts"]
    assert manifest["inputs"]
    assert "exploration.py" in manifest["renderer_sources"]
    assert list(output.glob("energy_*.pdf"))


def test_terminal_continuous_microscopic_opinions_survive_portable_export(tmp_path):
    raw, tasks = source(tmp_path, "micro", ["micro"])
    task = tasks[0]
    path = raw / "micro" / "raw" / (task["id"] + ".msgpack.lz4")
    record = read_record(path)
    opinions = np.linspace(-.8, .8, task["parameters"]["population"])
    record["result"]["frames"][-1]["microscopic_opinions"] = opinions
    write_record(path, task, record["result"])
    output = tmp_path / "portable"
    export_raw(raw, output)
    restored = Bundle(output).record(task)["result"]["frames"]
    np.testing.assert_array_equal(restored[-1]["microscopic_opinions"], opinions)
    assert all("microscopic_opinions" not in frame for frame in restored[:-1])


def test_numerical_publication_keeps_all_confidence_radii_and_explicit_epsilon_selection(tmp_path):
    settings = StudySettings(
        horizon=.04, bins=21, quadrature=3, record_tau=.02,
        epsilons=(.2, .4, .8), snapshot_taus=(.04,), adaptive_stopping=False,
        controls=((21, 3, 1.), (31, 3, 1.), (21, 5, 1.), (21, 3, .5)),
        numerical_reference_bins=21,
    )
    plan = apply_selection(StudyDesign(settings).freeze("main_smoke", ("numerics",)))
    raw, bundle, output = (tmp_path / name for name in ("raw", "bundle", "figures"))
    freeze_plan(raw / "plan.json", plan)
    synthetic_records(raw, plan)
    analyze(raw, bundle)
    before = (raw / "plan.json").read_bytes()

    main(["plot", "--run-dir", str(bundle), "--output-dir", str(output), "--figure", "numerical_controls"])
    manifest = json.loads((bundle / "figure_manifest.json").read_text())
    metadata = manifest["layouts"]["numerical_controls"]
    assert metadata["confidence_radii"] == [.2, .4, .8]
    assert metadata["reference_bins"] == 21
    assert (output / "numerical_controls.pdf").is_file()
    assert not list(output.glob("energy_*.pdf"))

    main(["plot", "--run-dir", str(bundle), "--output-dir", str(output / "epsilon-04"),
          "--figure", "numerical_controls", "--plot-set", "epsilon=0.4"])
    manifest = json.loads((bundle / "figure_manifest.json").read_text())
    assert manifest["layouts"]["numerical_controls"]["confidence_radii"] == [.4]
    assert (raw / "plan.json").read_bytes() == before


def test_matched_publication_and_response_supplement_use_authenticated_mean_curve_gaps(tmp_path):
    plan = design("smoke_matched", selection=ExperimentSelection(
        parameters={"horizon": .08},
        where={"dynamics": ("hk",), "recommender": ("random", "opinion_random")},
    ))
    raw, bundle, output = (tmp_path / name for name in ("raw", "bundle", "figures"))
    freeze_plan(raw / "plan.json", plan)
    synthetic_records(raw, plan)
    analyze(raw, bundle)
    data = Analysis(bundle)
    gaps = data.rows("conditional_energy_gaps", None)
    assert gaps and all(row["comparison_scope"] == "all_processes_conditional_mean" for row in gaps)
    assert all(row["window_policy"] == "pair_max_last_value" for row in gaps)
    assert all(0 <= row["relative_mean_absolute_gap"] < .01 for row in gaps)
    clocks = data.rows("conditional_means", None)
    assert all(row["release_clock_diagnostic"] and "node_relative_error" not in row for row in clocks)
    data.close()

    main(["plot", "--run-dir", str(bundle), "--output-dir", str(output),
          "--figure", "matched", "--figure", "response_factors"])
    manifest = json.loads((output / "manifest.json").read_text())
    assert set(manifest["layouts"]) == {"matched", "response_factors"}
    assert manifest["layouts"]["response_factors"]["error_metric"] == "relative_mean_absolute_gap"
    assert "theory.energy_statistics" in manifest["calculation_sources"]
    assert (output / "response_factors.txt").is_file()
    assert "energy_prediction_errors.csv" in manifest["output_sha256"]
    assert not (output / "area_prediction_errors.csv").exists()


def test_default_plot_keeps_single_recommendation_matched_experiments_renderable(tmp_path):
    plan = design("smoke_matched", selection=ExperimentSelection(
        parameters={"horizon": .08}, where={"dynamics": ("hk",), "recommender": ("random",)},
    ))
    raw, bundle, output = (tmp_path / name for name in ("raw", "bundle", "figures"))
    freeze_plan(raw / "plan.json", plan)
    synthetic_records(raw, plan)
    analyze(raw, bundle)
    main(["plot", "--run-dir", str(bundle), "--output-dir", str(output)])
    manifest = json.loads((output / "manifest.json").read_text())
    assert set(manifest["layouts"]) == {"matched"}
    assert not (output / "response_factors.pdf").exists()
