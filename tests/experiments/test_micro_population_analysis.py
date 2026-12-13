"""Microscopic population estimates never require a prediction or invent a time."""

from collections import defaultdict
from copy import deepcopy
import json

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from common.experiments.plans import freeze_plan
from experiments.paper_theory.__main__ import main
from experiments.paper_theory.evidence.analyze import analyze
from experiments.paper_theory.evidence.figures import Analysis
from experiments.paper_theory.evidence.main_design import StudyDesign, StudySettings
from experiments.paper_theory.evidence.micro_population_figures import render
from experiments.paper_theory.evidence.observations import micro_population_observations, micro_variation_components
from experiments.paper_theory.evidence.selection import ExperimentSelection, apply_selection
from theory.parameters import Parameters
from tests.experiments.test_theory_named_tasks import synthetic_records


class Collected:
    def __init__(self):
        self.rows = defaultdict(list)

    def add(self, name, row):
        self.rows[name].append(row)


def records():
    parameters = Parameters(population=20, bins=2, degree=2, recommendations=2, alpha=.02,
                            horizon=.2, record_tau=.02, quadrature=3).to_dict()
    output = []
    for initial in range(3):
        for branch in range(2):
            task = {"id": f"micro_{initial}_{branch}", "kind": "micro", "execution": "micro_only",
                    "parameters": parameters, "roles": ["population"], "initial": initial, "branch": branch,
                    "initial_seed": 17000 + initial, "process_seed": 24000 + 100 * initial + branch,
                    "selection": "weighted", "request_options": {"snapshot_taus": [0, .02, .2]}}
            endpoint = 5 if initial == branch == 0 else 10
            frames = []
            for step in (0, 1, endpoint):
                mass = .3 + .05 * initial + .02 * branch + .001 * step
                rho = np.array([mass, 1 - mass])
                frames.append({"step": step, "time": float(step), "rho": rho,
                               "edge": 2 * np.outer(rho, rho).ravel(), "exact_variance": mass * (1 - mass),
                               "exact_node_energy": .1 + mass, "exact_edge_energy": .2 + mass,
                               "exact_discordant": .3})
            output.append({"task": task, "result": {"initial_hash": f"state_{initial}", "frames": frames,
                           "stopping": {"mode": "ehk_natural", "executed_steps": endpoint, "max_steps": 10,
                                        "stop_reason": "halt" if endpoint < 10 else "horizon", "stable_steps": 61}}})
    return output


def test_micro_variance_matches_manual_components_and_retains_negative_initial_estimates():
    y = np.array([[[0], [2]], [[2], [4]], [[4], [6]]])
    values = micro_variation_components(y)
    assert values["process_variance"] == 2
    assert values["initial_variance_corrected"] == 3
    assert values["initial_variance_corrected_loio_min"] == 1
    assert values["initial_variance_corrected_loio_max"] == 7
    assert micro_variation_components(np.tile([[[0], [2]]], (3, 1, 1)))["initial_variance_corrected"] == -1
    assert not any("bias" in key or "prediction" in key for key in values)


def test_variable_terminal_steps_are_reported_and_do_not_fill_later_snapshots():
    cohort, tables = records(), Collected()
    micro_population_observations(cohort, tables)
    terminal = [row for row in tables.rows["micro_population_structure"] if row["observation"] == "terminal"]
    assert terminal and all(row["tau"] == "" and row["minimum_step"] == 5 and row["maximum_step"] == 10 for row in terminal)
    assert not [row for row in tables.rows["micro_population_structure"]
                if row["observation"] == "snapshot" and row["step"] == 10]
    absent = next(row for row in tables.rows["micro_population_coverage"] if row["step"] == 10)
    assert absent["observed_paths"] == 5 and absent["expected_paths"] == 6
    assert absent["status"] == "missing_observations" and not absent["complete"]
    terminal_paths = [row for row in tables.rows["micro_population_outcomes"] if row["observation"] == "terminal"]
    assert len(terminal_paths) == 6
    assert sorted({row["tau"] for row in terminal_paths}) == [.1, .2]
    assert {row["stop_reason"] for row in terminal_paths} == {"halt", "horizon"}
    variance = next(row for row in terminal if row["metric"] == "opinion_variance")
    assert np.isclose(variance["mean"], np.mean([r["result"]["frames"][-1]["exact_variance"] for r in cohort]))
    assert all("pair" not in record["result"] for record in cohort)


def test_missing_planned_process_prevents_an_ensemble_summary():
    cohort, tables = records(), Collected()
    micro_population_observations(cohort[:-1], tables, expected_tasks=[r["task"] for r in cohort])
    assert not tables.rows["micro_population_structure"]
    assert not tables.rows["micro_population_variation"]
    terminal = tables.rows["micro_population_coverage"][0]
    assert terminal["observed_paths"] == 5 and terminal["expected_paths"] == 6
    with pytest.raises(ValueError, match="repeats the same"):
        micro_population_observations([*cohort, cohort[0]], Collected())
    incompatible = deepcopy(cohort)
    incompatible[1]["result"]["initial_hash"] = "different_full_state"
    with pytest.raises(ValueError, match="complete initial state"):
        micro_population_observations(incompatible, Collected())


def test_renderer_uses_all_three_laws_and_five_sizes_without_prediction_residuals(tmp_path):
    tables = Collected()
    for population in (250, 500, 1000, 2000, 4000):
        for rule in ("hk", "deffuant"):
            for recommender, steepness in (("random", 1.), ("opinion_random", 4.), ("structure_random_l0", 4.)):
                cohort = deepcopy(records())
                for record in cohort:
                    record["task"]["parameters"].update(population=population, dynamics=rule,
                                                         recommender=recommender, steepness=steepness)
                micro_population_observations(cohort, tables)
    result = render(tables.rows, tmp_path)
    assert result["populations"] == [250, 500, 1000, 2000, 4000]
    assert len(result["recommendations"]) == 3
    assert result["terminal_step_range"] == [5, 10]
    assert "own actual terminal" in result["caption"]
    assert all((tmp_path / name).is_file() for name in result["files"])
    assert "prediction" not in {row["metric"] for row in tables.rows["micro_population_variation"]}
    with pytest.raises(ValueError, match="no complete recorded cohort"):
        render(tables.rows, tmp_path / "unobserved", parameters={"observation": "snapshot", "tau": .2})


def test_public_offline_analysis_and_plot_work_with_zero_pairs(tmp_path, monkeypatch):
    settings = StudySettings(horizon=.04, bins=3, quadrature=3, record_tau=.02, epsilons=(.4,),
                             snapshot_taus=(.02, .04), populations=(20,), population_kernel_indices=(0,),
                             population_initials=3, population_branches=2, population_horizon=.04,
                             adaptive_stopping=False)
    plan = apply_selection(StudyDesign(settings).freeze("population", ("population",)),
                           ExperimentSelection(parts=("micro",), where={"dynamics": ("hk",)}))
    raw, bundle, output = tmp_path / "raw", tmp_path / "bundle", tmp_path / "figures"
    freeze_plan(raw / "plan.json", plan)
    synthetic_records(raw, plan)

    def forbidden(*args, **kwargs):
        raise AssertionError("offline micro statistics must not execute a solver")

    monkeypatch.setattr("common.runtime.process.run_binary", forbidden)
    report = analyze(raw, bundle)
    assert report["pair"] == report["matched_comparisons"] == 0
    data = Analysis(bundle)
    assert not data.bundle.manifest["pairs"]
    assert data.rows("micro_population_structure", .4)
    assert data.rows("micro_population_variation", .4)
    assert all(row["stop_reason"] == "unknown" for row in data.rows("micro_population_outcomes", .4))
    data.close()
    main(["plot", "--run-dir", str(bundle), "--output-dir", str(output), "--figure", "population_micro"])
    manifest = json.loads((output / "manifest.json").read_text())
    assert set(manifest["layouts"]) == {"population_micro"}
    assert manifest["layouts"]["population_micro"]["observation"] == "terminal"
    assert any("micro_population_structure" in key for key in manifest["inputs"])
    assert not (output / "population.pdf").exists()
    main(["plot", "--run-dir", str(bundle), "--output-dir", str(output / "default")])
    assert (output / "default" / "population_micro.pdf").is_file()
    assert not list((output / "default").glob("energy_*.pdf"))
    analyze(bundle)
    assert json.loads((bundle / "analysis_manifest.json").read_text())["cache"]["computed"] == 0
