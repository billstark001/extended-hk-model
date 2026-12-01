"""Synthetic checks for state classification and paired recommendation analysis."""
from experiments.paper.interventions.timing import design as timing_design


import networkx as nx
import numpy as np
import pandas as pd
import pytest
from dataclasses import replace
from ehk.domain import to_wire
from tests.experiments.recommendation_fixtures import (arm as fixture_arm, exposure, point as fixture_point,
                                                     plan as fixture_plan, stage as fixture_stage, staged)

from common.io.json import fingerprint
from ehk.metrics.homophily import mean_followee_edge_concordance, uniform_concordance_probability
from ehk.metrics.pathway import first_passage
from ehk.metrics.trajectory import pathway_index
from experiments.paper.interventions.staged_switching import design as cfg
from experiments.paper.interventions.staged_switching.analysis import (
    completed_cell_task_ids,
    contrast_table,
    coverage_by_setting,
    stage_gate,
    stage_interactions,
)
from experiments.paper.interventions.staged_switching.design import generate_tasks, select_stages
from experiments.paper.comparison_protocol import EFFECTS
from ehk.analysis.arms import (
    summarize_arm,
)
from experiments.paper.sensitivity.recommender_variants import design as variants_design


def test_consensus_and_separated_opinions_have_different_passages():
    assert uniform_concordance_probability(0.45) == pytest.approx(0.399375)
    assert first_passage([(0, 1, 0.5)]).label == "simultaneous"
    assert first_passage([(0, 0, 0), (16, 1, 0), (32, 1, 0.2)]).label == "PbS"
    assert first_passage([(0, 0, 0), (16, 0, 0.2), (32, 1, 0.2)]).label == "SbP"
    assert first_passage([(0, 0, 0), (16, 1, 0)]).label == "separation_only"
    assert first_passage([(0, 0, 0), (16, 0, 0.2)]).label == "segregation_only"
    assert first_passage([(0, 0, None), (16, 0, 0)]).label == "unavailable"
    assert first_passage([(0, 0, 0), (16, 0, 0)]).label == "neither"


def test_edge_and_agent_weighting_are_explicit_and_iw_is_signed():
    graph = nx.DiGraph([(0, 1), (0, 2), (1, 0)])
    assert mean_followee_edge_concordance(graph, np.array([0, 0, 1]), 0.45) == pytest.approx(0.75)
    p, h = np.array([0, 0.5, 0.1]), np.array([0, 0, 1])
    assert pathway_index(p, h) == pytest.approx(0.7)
    assert pathway_index(p, h, endpoint_complement=False) == pytest.approx(-0.2)


def test_checkpoints_use_only_current_state_and_recent_activity():
    def point(step, separation, excess, move):
        return fixture_point(step, separation=separation, excess=excess,
                             counters=replace(exposure(), updates=int(step > 0)*10, absolute_shift=move))

    points = [point(0, 0.23, 0, 0), point(16, 0.42, 0.02, 1), point(112, 0.5, 0.09, 0), point(128, 0.5, 0.09, 0)]
    assert {stage: row.step for stage, row in select_stages(points).items()} == {
        "early": 0,
        "middle": 16,
        "late": 128,
    }
    assert set(select_stages(points[:-1])) == {"early", "middle"}


def test_timing_gate_uses_same_seed_stage_contrasts_and_complete_evidence():
    def stage(effect):
        return fixture_stage(arms={name: fixture_arm(endpoints=(fixture_point(separation=value),))
                                  for name, value in {"hold": .25, "switch": .25+effect}.items()})

    template = generate_tasks("staged")[0]
    tasks = [replace(template, id=str(i), sensitivity="core") for i in range(4)]
    records = {task.id: staged({"early": stage(0), "late": stage(.1)}) for task in tasks}
    assert stage_gate(tasks, records).passed
    sensitivity = [replace(template, id=f"s{i}", sensitivity="epsilon") for i in range(2)]
    records.update({task.id: staged({"early": stage(0), "late": stage(-.2)}) for task in sensitivity})
    gate = stage_gate([*tasks, *sensitivity], records)
    assert gate.passed and gate.n == gate.planned_core == gate.completed_core == 4
    records.pop("0")
    assert not stage_gate([*tasks, *sensitivity], records).passed


def test_design_covers_core_cells_and_paired_single_factor_sensitivities():
    staged, timing = ((timing_design.generate_tasks(name) if name == "staged_timing" else generate_tasks(name)) for name in ("staged", "staged_timing"))
    variants = variants_design.generate_tasks()
    assert len(staged) == len(variants) == 496 and len(timing) == 432
    assert cfg.SETTINGS == [
        (0.01, 0.30), (0.03, 0.10), (0.05, 0.05), (0.10, 0.03), (0.30, 0.01),
        (0.01, 0.10), (0.03, 0.30), (0.10, 0.01), (0.30, 0.03),
    ]
    assert all(task.sensitivity == "core" for task in timing)
    for a, b in zip(staged, timing):
        assert a.metadata.RNG != b.metadata.RNG
    for tasks in (staged, variants):
        assert len({task.id for task in tasks}) == len(tasks)
        assert [task.replicate for task in tasks] == sorted(task.replicate for task in tasks)
        cells = {}
        for task in tasks:
            metadata = task.metadata
            key = task.setting, metadata.HKParams.RepostRate
            cells.setdefault(key, set()).add(task.replicate)
        assert len(cells) == 31 and all(replicates == set(range(16)) for replicates in cells.values())
        center = {
            task.replicate: task.metadata.RNG
            for task in tasks if task.sensitivity == "core"
            and task.metadata.HKParams.Influence == 0.05
            and task.metadata.HKParams.RepostRate == 0.1
        }
        for task in tasks:
            if task.sensitivity != "core":
                assert task.metadata.RNG == center[task.replicate]


@pytest.mark.parametrize("study, expected_count, expected_hash", [
    ("staged", 304, "556698b6805ec4ca177dcb1f6f5a613caef9aa150bfe551c9ee10538a7e1c8d5"),
    ("staged_timing", 240, "f98a184b8f0ef72a6914c99a0a0298c60b8972e7aec1ce9c54f7a1f1976a9181"),
])
def test_extension_preserves_every_existing_task_field(study, expected_count, expected_hash):
    existing_settings = {(0.01, 0.30), (0.03, 0.10), (0.05, 0.05), (0.10, 0.03), (0.30, 0.01)}
    tasks = variants_design.generate_tasks() if study == "recommender_variants" else (timing_design.generate_tasks(study) if study == "staged_timing" else generate_tasks(study))
    existing = [task for task in tasks if (
        task.metadata.HKParams.Influence, task.metadata.HKParams.RewiringRate
    ) in existing_settings]
    assert len(existing) == expected_count
    assert fingerprint(to_wire(sorted(existing, key=lambda task: task.id))) == expected_hash
    seeds = [fingerprint(task.metadata.RNG) for task in tasks if task.sensitivity == "core"]
    assert len(seeds) == len(set(seeds))


def test_variants_long_trajectory_cap_keeps_coordinate_seed_protocol():
    tasks = variants_design.generate_tasks()
    assert len(tasks) == 496 and all(t.metadata.MaxSimulationStep == 20000 for t in tasks)
    for task in tasks:
        hk = task.metadata.HKParams
        coordinate = cfg.SETTINGS.index((hk.Influence, hk.RewiringRate)) * 3 + cfg.REPOST_RATES.index(hk.RepostRate)
        seed = (2 << 40) + coordinate * 16 + task.replicate
        assert task.metadata.RNG.Seed1 == f"0x{0x45484B0000000000 + seed:016x}"
        assert task.metadata.RNG.Seed2 == f"0x{0xB9B7B4FFFFFFFFFF - seed:016x}"


def test_contrasts_and_stage_interactions_keep_measurement_settings_separate():
    rows = []
    for group, epsilon, history, delta in (("core", 0.45, 0, 0.1), ("epsilon", 0.35, 0, 0.5), ("history", 0.45, 2, -0.1)):
        for replicate in range(2):
            for stage in ("early", "late"):
                for arm in ("hold", "switch"):
                    row = {
                        "task_id": f"{group}-{replicate}", "sensitivity": group, "setting": group,
                        "epsilon": epsilon, "history": history, "repost": 0.1, "stage": stage, "arm": arm,
                        **dict.fromkeys(EFFECTS, 0.0),
                    }
                    row["separation_change"] = delta if stage == "late" and arm == "switch" else 0
                    rows.append(row)
    runs = pd.DataFrame(rows)
    contrasts = contrast_table(runs)
    pooled = contrasts[(contrasts["setting"] == "all") & (contrasts["stage"] == "late") & (contrasts["metric"] == "separation_change")]
    assert len(pooled) == 3 and set(pooled["n"]) == {2}
    assert dict(zip(pooled["sensitivity"], pooled["mean"])) == pytest.approx({"core": 0.1, "epsilon": 0.5, "history": -0.1})
    interactions = stage_interactions(runs)
    pooled = interactions[(interactions["setting"] == "all") & (interactions["metric"] == "separation_change") & (interactions["earlier"] == "early") & (interactions["later"] == "late")]
    assert dict(zip(pooled["sensitivity"], pooled["mean"])) == pytest.approx({"core": 0.1, "epsilon": 0.5, "history": -0.1})


def test_setting_coverage_keeps_missing_stages_visible():
    tasks = generate_tasks("staged")
    records = {tasks[0].id: staged({"early": fixture_stage()})}
    coverage = coverage_by_setting(fixture_plan(tasks=tasks), records)
    assert len(coverage) == 31 and sum(row.planned for row in coverage) == 496
    assert sum(row.completed for row in coverage) == 1
    assert sum(row.stages["early"] for row in coverage) == 1
    assert sum(row.stages["late"] for row in coverage) == 0


def test_complete_cell_selection_excludes_partially_finished_repeats():
    tasks = generate_tasks("staged")
    first = [task for task in tasks if task.setting == tasks[0].setting
             and task.metadata.HKParams.RepostRate == 0 and task.replicate < 2]
    second = [task for task in tasks if task.setting == tasks[0].setting
              and task.metadata.HKParams.RepostRate == 0.1 and task.replicate < 2]
    selected = [*first, *second]
    records = {task.id: staged() for task in selected[:3]}
    assert completed_cell_task_ids(fixture_plan(tasks=selected), records) == {task.id for task in first}


def test_stage_passage_keeps_reference_order_and_marks_window_censoring():
    def point(step, separation, excess):
        return fixture_point(step, separation=separation, excess=excess)

    prefix = [point(0, 0.1, 0), point(16, 0.1, 0.2)]
    arm = fixture_arm(endpoints=(point(256, .6, .2), point(768, .7, .2)),
                      opinions=(-.7, -.7, .7, .7), status="unresolved")
    arm.endpoints[-1].exposure.policy.cross_confident = 3
    arm.endpoints[-1].exposure.bridge.cross_confident = 7
    result = summarize_arm(arm, iter(prefix))
    assert result.pathway == "SbP"
    assert (result.segregation_step, result.separation_step) == (16, 256)
    assert result.window_pathway == "left_censored"
    assert result.window_separation_step is None and result.window_segregation_step is None
    assert result.non_exploration_cross_confident == 10


def test_new_exposure_protocol_requires_actual_counters():
    from ehk.domain import Exposure, parse_dataclass
    with pytest.raises(TypeError, match="requested"):
        parse_dataclass(Exposure, {"updates": 5})


def test_new_analysis_rejects_old_design_schema(tmp_path):
    from ehk.domain import freeze_plan
    from experiments.paper.interventions.staged_switching import analysis

    freeze_plan(tmp_path / "plan.json", replace(fixture_plan(tasks=generate_tasks("staged")[:1]), schema=1))
    with pytest.raises(ValueError, match="design version"):
        analysis.read_study(tmp_path)


def test_late_exposure_plot_covers_every_repost_setting(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    from experiments.paper.interventions.staged_switching import plot

    captured = []

    def save(fig, path):
        captured.append([ax.get_title() for ax in fig.axes])
        plt.close(fig)

    monkeypatch.setattr(plot, "plt_save_and_close", save)
    rows = pd.DataFrame([
        {"stage": "late", "arm": "hold", "epsilon": 0.45, "history": 0, "repost": repost,
         "updates": 10, "non_exploration_cross_camp": 2, "non_exploration_cross_confident": 1, "non_exploration_cross_rewire": 0,
         "cross_camp": 2, "cross_confident": 1, "cross_rewire": 0}
        for repost in cfg.REPOST_RATES
    ])
    plot.plot_late_exposure(rows, tmp_path)
    assert captured == [["Repost probability 0", "Repost probability 0.1", "Repost probability 0.25"]]
