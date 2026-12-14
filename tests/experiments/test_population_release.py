"""Own-window microscopic releases preserve replication and endpoint semantics."""

from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from experiments.paper_theory.evidence.population_release import (
    GROUP_TABLE, PROCESS_TABLE, SUMMARY_TABLE, excess_concordance, process_observation, summaries, tail_count, write_csv,
)
from theory.parameters import Parameters
from theory.release import release_clock


def process(initial=0, branch=0):
    task = {"id": f"process-{initial}-{branch}", "kind": "micro", "execution": "micro_only",
            "micro_stopping": {"mode": "ehk_natural"}, "initial": initial, "branch": branch,
            "initial_seed": 17000 + initial, "process_seed": 24000 + 100 * initial + branch,
            "parameters": Parameters(alpha=.02, horizon=400, population=20, bins=2,
                                     degree=2, recommendations=2).to_dict()}
    time = np.array([0, 1, *range(5, 101, 5), 103], dtype=float)
    opinions = np.array([-.5] * 10 + [.5] * 10)
    frames = [{"step": int(t), "time": t, "exact_variance": .25,
               "exact_node_energy": float(np.exp(-t / 10)),
               "exact_edge_energy": float(np.exp(-t / 20))} for t in time]
    frames[-1].update(rho=np.array([.5, .5]), edge=np.array([.8, .1, .3, .8]),
                      microscopic_opinions=opinions)
    result = {"initial_hash": f"state-{initial}", "frames": frames,
              "stopping": {"mode": "ehk_natural", "executed_steps": 103, "max_steps": 20000,
                           "stable_steps": 61, "stop_reason": "halt"}}
    return task, result


def test_observation_uses_actual_terminal_and_actual_marginals_without_tail_hold():
    task, result = process()
    row = process_observation(task, result)
    assert row["observation_tau"] == 2.06
    assert not row["reaches_tau120"]
    assert row["opinion_variance"] == .25
    # e=[[.4,.05],[.15,.4]], diagonal independent mass=.495.
    assert np.isclose(row["excess_concordance"], .305)
    tau = np.array([f["time"] for f in result["frames"]]) * .02
    expected = release_clock(tau, [f["exact_node_energy"] for f in result["frames"]])
    assert row["theta_node"] == expected.area
    assert row["node_tail_reference"] == expected.plateau
    assert row["tail_samples"] == tail_count(len(tau))
    assert not row["node_plateau_confirmed"]
    assert not row["plateau_pair_confirmed"]
    assert row["delta"] == np.log(row["theta_edge"] / row["theta_node"])


def test_group_summaries_average_process_logs_and_use_one_initial_sem():
    rows = []
    for g in range(4):
        for b in range(4):
            task, result = process(g, b)
            row = process_observation(task, result)
            row["theta_node"], row["theta_edge"] = 1 + g + b, 2 + 3 * g + b
            row["delta"] = np.log(row["theta_edge"] / row["theta_node"])
            rows.append(row)
    groups, values = summaries(rows)
    delta = next(r for r in values if r["metric"] == "delta")
    group_means = [np.mean([r["delta"] for r in rows if r["initial"] == g]) for g in range(4)]
    assert delta["mean"] == np.mean(group_means)
    assert delta["se"] == np.std(group_means, ddof=1) / 2
    assert delta["confirmed_count"] == 0 and delta["confirmed_total"] == 16
    assert len(groups) == 20 and len(values) == 5
    assert delta["mean"] != np.log(np.mean([r["theta_edge"] for r in rows]) / np.mean([r["theta_node"] for r in rows]))
    with pytest.raises(ValueError, match="all four initial"):
        summaries(rows[:-1])
    duplicate = deepcopy(rows)
    duplicate[0] = duplicate[1]
    with pytest.raises(ValueError, match="all four initial"):
        summaries(duplicate)


def test_invalid_release_is_not_silently_filtered_and_gzip_capture_is_deterministic(tmp_path):
    task, result = process()
    for frame in result["frames"]:
        frame["exact_node_energy"] = .2
    with pytest.raises(ValueError, match="no process can be silently omitted"):
        process_observation(task, result)
    path = tmp_path / "process.csv.gz"
    write_csv(path, [{"metric": "a", "value": .12345678901234567}])
    first = path.read_bytes()
    write_csv(path, [{"metric": "a", "value": .12345678901234567}])
    assert first == path.read_bytes()


def test_public_release_analysis_and_relocated_table_only_plot(tmp_path, monkeypatch):
    """The complete source-defined matrix reaches the registered offline layout."""
    from common.experiments.plans import freeze_plan
    from common.io.json import atomic_json
    from common.io.records import write_record
    from experiments.paper_theory.__main__ import main
    from experiments.paper_theory.evidence.analyze import analyze
    from experiments.paper_theory.evidence.figures import Analysis
    from experiments.paper_theory.evidence.main_design import StudyDesign, StudySettings
    from experiments.paper_theory.evidence.population_micro import POPULATIONS, KERNEL_INDICES
    from experiments.paper_theory.evidence.selection import apply_selection

    settings = StudySettings(horizon=400., bins=2, quadrature=3, record_tau=.02, epsilons=(.4,),
                             snapshot_taus=(2.06,), populations=POPULATIONS, population_horizon=400.,
                             population_kernel_indices=KERNEL_INDICES, population_initials=4,
                             population_branches=4, adaptive_stopping=False)
    plan = StudyDesign(settings).freeze("population_micro", ("population",))
    for task in plan["tasks"]:
        task.update(execution="micro_only", micro_stopping={"mode": "ehk_natural"})
    plan = apply_selection(plan)
    raw, bundle = tmp_path / "raw", tmp_path / "analysis"
    freeze_plan(raw / "plan.json", plan)
    expected_processes = []
    for task in plan["tasks"]:
        _, result = process(task["initial"], task["branch"])
        n, g, b = task["parameters"]["population"], task["initial"], task["branch"]
        result["initial_hash"] = f"N{n}-initial{g}"
        result["frames"][-1]["microscopic_opinions"] = np.repeat([-.5, .5], n // 2)
        for frame in result["frames"]:
            frame["exact_node_energy"] = float(np.exp(-frame["time"] / (9 + g + .1 * b)))
            frame["exact_edge_energy"] = float(np.exp(-frame["time"] / (18 + 2 * g + .1 * b)))
        expected_processes.append(process_observation(task, result))
        write_record(raw / "micro" / "raw" / (task["id"] + ".msgpack.lz4"), task, result)
    atomic_json(raw / "micro" / "binding.json", {"binary_sha256": "fixture", "request_schema_sha256": "fixture"})
    report = analyze(raw, bundle)
    assert report["micro"] == 480 and report["pair"] == report["measure"] == 0
    data = Analysis(bundle)
    processes = data.rows(PROCESS_TABLE, .4)
    groups, summary = data.rows(GROUP_TABLE, .4), data.rows(SUMMARY_TABLE, .4)
    assert (len(processes), len(groups), len(summary)) == (480, 600, 150)
    expected_groups, expected_summary = summaries(expected_processes)
    def identity(row):
        return tuple(row[name] for name in ("metric", "rule", "recommender", "population")) + (row.get("initial", -1),)

    assert sorted([{key: row[key] for key in expected_summary[0]} for row in summary], key=identity) == sorted(expected_summary, key=identity)
    assert sorted([{key: row[key] for key in expected_groups[0]} for row in groups], key=identity) == sorted(expected_groups, key=identity)
    data.close()
    analyze(bundle)
    assert json.loads((bundle / "analysis_manifest.json").read_text())["cache"]["computed"] == 0
    copied = tmp_path / "relocated" / "analysis"
    shutil.copytree(bundle, copied)
    raw.rename(tmp_path / "disconnected_raw")
    elsewhere = tmp_path / "other_cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    def forbidden(*args, **kwargs):
        raise AssertionError("table-only publication used raw observations, a solver or release recomputation")

    monkeypatch.setattr("experiments.paper_theory.evidence.bundle.Bundle.record", forbidden)
    monkeypatch.setattr("experiments.paper_theory.evidence.population_release.process_observation", forbidden)
    monkeypatch.setattr("experiments.paper_theory.evidence.population_release.release_clock", forbidden)
    monkeypatch.setattr("common.runtime.process.run_binary", forbidden)
    original_stat = Path.stat

    def guarded_stat(path, *args, **kwargs):
        if path.is_relative_to(raw) or "extended-hk-model-paper" in path.parts:
            raise AssertionError("plot consulted original raw run or manuscript checkout")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", guarded_stat)
    output = tmp_path / "figures"
    main(["plot", "--run-dir", str(copied), "--output-dir", str(output),
          "--figure", "population_release", "--plot-set", "epsilon=0.4"])
    manifest = json.loads((output / "manifest.json").read_text())
    assert set(manifest["layouts"]) == {"population_release"}
    assert all(any(name in key for key in manifest["inputs"]) for name in (PROCESS_TABLE, GROUP_TABLE, SUMMARY_TABLE))
    assert manifest["layouts"]["population_release"]["layout"]["all_markers_solid"]
    assert (output / "population.pdf").is_file()
    assert not list(output.glob("energy_*.pdf"))
