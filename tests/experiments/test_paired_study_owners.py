"""Historical reads retain their identity while each scientific study owns new plans."""
from dataclasses import replace

import pytest

from common.io.json import sha
from common.runtime.failures import ProtocolError
from ehk.domain import CampaignProtocol, freeze_plan
from ehk.analysis.storage import StudyStore
from experiments.paper.interventions.staged_switching import analysis as staged, study as staged_study
from experiments.paper.interventions.timing import analysis as timing, study as timing_study
from experiments.paper.sensitivity.recommender_variants import analysis as variants, study as variant_study


@pytest.mark.parametrize("owner,factory", ((staged, lambda: staged_study.make_plan("staged")),
                                            (timing, timing_study.make_plan)))
def test_historical_plan_is_read_without_upgrading_or_rebinding(tmp_path, owner, factory):
    current = factory()
    assert current.schema == 4 and current.protocol.campaign is None
    current = replace(current, tasks=current.tasks[:1])
    historical = replace(current, schema=3, protocol=replace(current.protocol,
        campaign=CampaignProtocol(order=("staged", "recommender_variants", "staged_timing"),
                                  max_native_workers=6, timing_requires="core_stage_gate")))
    saved = freeze_plan(tmp_path / "plan.json", historical)
    before = sha(tmp_path / "plan.json")
    with StudyStore(tmp_path):
        pass
    plan, records = owner.read_study(tmp_path)
    assert plan == saved and records == {}
    assert sha(tmp_path / "plan.json") == before
    with pytest.raises(ProtocolError, match="plan changed.*new output directory"):
        freeze_plan(tmp_path / "plan.json", current)
    assert sha(tmp_path / "plan.json") == before


@pytest.mark.parametrize("schema", (3, 4))
def test_variants_rejects_older_result_protocols(tmp_path, schema):
    current = variant_study.make_plan()
    freeze_plan(tmp_path / "plan.json", replace(current, schema=schema, tasks=current.tasks[:1]))
    before = sha(tmp_path / "plan.json")
    with pytest.raises(ValueError, match="design version"):
        variants.read_study(tmp_path)
    with pytest.raises(ProtocolError, match="plan changed.*new output directory"):
        freeze_plan(tmp_path / "plan.json", current)
    assert sha(tmp_path / "plan.json") == before


def test_timing_reader_is_independent_of_staged_version_selection(tmp_path, monkeypatch):
    from experiments.paper.interventions.staged_switching import design

    plan = timing_study.make_plan()
    freeze_plan(tmp_path / "plan.json", replace(plan, tasks=plan.tasks[:1]))
    with StudyStore(tmp_path):
        pass
    monkeypatch.setattr(design, "DESIGN_VERSION", 999)
    assert timing.read_study(tmp_path)[0].profile == "staged_timing"
    with pytest.raises(ValueError, match="unexpected.*experiment plan"):
        staged.read_study(tmp_path)
