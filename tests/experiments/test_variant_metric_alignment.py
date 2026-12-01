"""Canonical measurement preparation follows task-local scientific parameters."""
from dataclasses import replace
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from ehk.domain import Binding, FullResult, freeze_plan
from experiments.paper.sensitivity.recommender_variants import design, study
from experiments.paper.validation.pathway_metrics.alignment import core, raw, report
from tests.experiments import recommendation_fixtures as fixtures


@pytest.mark.parametrize('local', [False, True])
def test_prepare_resolves_every_planned_arm_from_its_actual_registry(tmp_path, monkeypatch, local):
    full = study.make_plan()
    task = next(t for t in full.tasks if design.is_local(t, full.protocol) == local)
    plan = freeze_plan(tmp_path/'plan.json', replace(full, tasks=(task,)))
    registry = design.variant_arms(plan.protocol, task)
    arms = {name: fixtures.arm(raw_record=f'raw/{task.id}/full/{name}') for name in registry}
    layout = SimpleNamespace(plan=plan, binding=Binding(binary_sha256='binary-origin'), raw_root=tmp_path)
    monkeypatch.setattr(raw, '_required_files', lambda path: ())
    prepared = core._prepare_task(layout, task, FullResult(arms=arms), 'input')
    assert len(prepared.paths) == (21 if local else 14)
    for path in prepared.paths:
        expected = task.metadata.RecSysParams.with_overrides(registry[path.arm].parameters)
        assert json.loads(path.expected_rec_params_json) == json.loads(core.canonical(expected))


def test_prepare_rejects_a_local_control_at_an_ordinary_task(tmp_path, monkeypatch):
    full = study.make_plan()
    task = next(t for t in full.tasks if not design.is_local(t, full.protocol))
    plan = freeze_plan(tmp_path/'plan.json', replace(full, tasks=(task,)))
    name = next(iter(design.local_arms()))
    layout = SimpleNamespace(plan=plan, binding=Binding(binary_sha256='binary-origin'), raw_root=tmp_path)
    monkeypatch.setattr(raw, '_required_files', lambda path: ())
    with pytest.raises(ValueError, match='outside its declared task scope'):
        core._prepare_task(layout, task, FullResult(arms={name: fixtures.arm(raw_record='raw/local')}), 'input')


def test_report_uses_actual_horizons_for_long_and_naturally_stopped_variants():
    provenance = SimpleNamespace(comparison=SimpleNamespace(status='complete', endpoint_complement=True))
    text = report.markdown_report(pd.DataFrame({'end_I_p': [.5]}), pd.DataFrame(), pd.DataFrame(), provenance)
    assert '实际起止时刻' in text and '自然停止后不补轨迹' in text
    assert '512步评价' not in text


@pytest.mark.parametrize('end', [2, 61])
def test_first_passage_keeps_a_true_off_cadence_terminal_observation(end):
    keys = dict(profile='recommender_variants', task_id='task', stage='full', arm='Random')
    steps = [*range(0, end, 16), end]
    points = pd.DataFrame([dict(keys, step=step, separation=.5 if step == end else .1,
                               excess_concordance=.2 if step == end else 0.) for step in steps])
    endpoints = pd.DataFrame([dict(keys, sensitivity='core', epsilon=.45, history=0,
        influence=.05, rewiring=.05, repost=.1, start_step=0, end_step=end,
        followup_steps=end, I_w=.7, terminal_outcome='two groups')])
    result = report.pathway_table(points, endpoints).iloc[0]
    assert result.separation_step == result.segregation_step == end
