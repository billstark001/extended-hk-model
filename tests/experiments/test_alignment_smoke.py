from experiments.paper.validation.pathway_metrics.alignment.smoke import input_plan
from types import SimpleNamespace

import pytest


def test_alignment_inputs_include_full_variants_and_branch_prefixes():
    variants = input_plan('recommender_variants')
    staged = input_plan('staged')
    assert len(variants.tasks) == len(staged.tasks) == 3
    assert len(variants.protocol.variant_arms) == 14
    assert staged.protocol.window == 32
    for plan in (variants, staged):
        assert all(task.metadata.NodeCount == 500 and task.metadata.MaxSimulationStep == 64 for task in plan.tasks)
        assert plan.protocol.reference_horizon == 64
        assert all(task.metadata.HKParams.RepostRate == .1 for task in plan.tasks)


@pytest.mark.parametrize('matching', [True, False])
def test_resume_preserves_authenticated_bundle_generation(tmp_path, monkeypatch, matching):
    from experiments.paper.validation.pathway_metrics.alignment import smoke
    from experiments.paper import study_registry
    for profile in ('staged','recommender_variants'):
        path = tmp_path/'bundles'/profile/'data/manifest.json'
        path.parent.mkdir(parents=True)
        path.write_bytes(b'original authenticated generation')
    monkeypatch.setattr(smoke.paired,'run_dataset',lambda *a,**k:SimpleNamespace(state='complete'))
    monkeypatch.setattr(study_registry,'study_services',lambda *a:(None,None))
    monkeypatch.setattr(smoke,'read_plan',lambda *a:SimpleNamespace(plan_fingerprint='plan',tasks=(1,2,3)))
    monkeypatch.setattr(smoke,'read_bundle_manifest',lambda *a:SimpleNamespace(
        plan_fingerprint='plan' if matching else 'different',completed=3))
    def forbidden(*args,**kwargs):
        pytest.fail('resume must not replace a frozen export with a new timestamp/generation')
    monkeypatch.setattr(smoke,'export_bundle',forbidden)
    if matching:
        assert len(smoke.create_inputs(tmp_path,tmp_path/'smp'))==2
    else:
        with pytest.raises(ValueError,match='differs'):
            smoke.create_inputs(tmp_path,tmp_path/'smp')
