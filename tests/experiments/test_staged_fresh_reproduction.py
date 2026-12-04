"""Prespecified stages may be unobserved in a fresh scientific repetition."""

import json
import shutil
from dataclasses import replace

from common.io.json import atomic_json
from ehk.analysis.storage import StudyStore
from ehk.domain import Binding, freeze_plan
from experiments.paper.interventions.staged_switching import manuscript
from experiments.paper.interventions.staged_switching.design import generate_tasks
from experiments.paper.interventions.staged_switching.figure_models import IllustrativeCase
from tests.experiments.recommendation_fixtures import arm, exposure, plan, point, stage, staged
from tools.paper_records.bundle import export_dataset


def test_unreached_case_stage_does_not_block_all_three_manuscript_figures(tmp_path, monkeypatch):
    source, bundle, plots = (tmp_path / name for name in ("new-generated", "bundle", "plots"))
    source.mkdir()
    atomic_json(source / "runtime/binding.json", Binding(binary_sha256="a" * 64))
    task = generate_tasks("staged")[0]
    frozen = freeze_plan(source / "plan.json", plan(tasks=(task,)))
    endpoints = (point(0), point(512, counters=replace(exposure(), updates=100)))
    branch = arm(endpoints=endpoints, raw_record="/unused-synthetic-native-path")
    # A complete task can legitimately finish without reaching its later checkpoint.
    record = staged(stages={"early": stage(0, {name: branch for name in ("hold", "switch", "bridge")})})
    with StudyStore(source) as store:
        store.put_task(task, record, plan=frozen)
    result = export_dataset(source, bundle)
    assert result.completed == result.planned == 1
    monkeypatch.setattr(manuscript, "CASES", (IllustrativeCase("declared", task.id, "late", "Declared case"),))
    specs = manuscript.prepare(bundle, plots)
    missing = specs.panels["case_declared_separation"]
    assert not missing.arms and missing.checkpoint is None
    assert "Stage not reached" in missing.title
    shutil.rmtree(source)
    shutil.rmtree(bundle)
    manuscript.compose(plots)
    manifest = json.loads((plots / "figure_manifest.json").read_text(encoding="utf-8"))
    assert manifest["completed"] == manifest["planned"] == 1
    for name in ("staged_policy_effects", "staged_bridge_effects", "staged_intervention_cases"):
        assert (plots / "figures" / f"{name}.pdf").stat().st_size > 1000
