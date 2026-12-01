"""Public dispatch follows scientific owners without starting simulations."""

import json

import pytest

from experiments.paper import run


def test_campaign_preview_uses_separate_staged_and_timing_design_owners(monkeypatch, capsys):
    from experiments.paper.interventions.staged_switching import study as staged
    from experiments.paper.interventions.timing import study as timing

    monkeypatch.setattr(staged, "make_plan", lambda name: {"owner": "staged", "profile": name})
    monkeypatch.setattr(timing, "make_plan", lambda: {"owner": "timing"})
    run.main(["recommendation", "--plan-only"])
    assert json.loads(capsys.readouterr().out) == [{"owner": "staged", "profile": "staged"}, {"owner": "timing"}]


@pytest.mark.parametrize("profile", ["staged", "staged_timing"])
def test_intervention_execution_dispatches_to_its_owner_with_the_owner_signature(profile, tmp_path, monkeypatch):
    from experiments.paper.interventions.staged_switching import study as staged
    from experiments.paper.interventions.timing import study as timing

    calls = []
    monkeypatch.setattr(run, "workspace_dir", lambda *args: tmp_path)
    monkeypatch.setattr(staged, "run_study", lambda *args: calls.append(("staged", args)))
    monkeypatch.setattr(timing, "run_study", lambda *args, **kwargs: calls.append(("timing", args, kwargs)))
    run.main([profile, "--smp-binary", str(tmp_path / "unused")])
    assert calls[0][0] == ("timing" if profile == "staged_timing" else "staged")
    assert calls[0][1][0] == profile
    assert len(calls[0][1]) == 4
    if profile == "staged_timing":
        assert calls[0][2] == {"stage_evidence": None}


def test_original_adapter_receives_a_constructed_design_instead_of_importing_paper(tmp_path, monkeypatch):
    observed = []
    monkeypatch.setattr(run, "init_logger", lambda *args: None)
    monkeypatch.setattr(run, "run_simulations", lambda plan, *args: observed.append(plan))
    run.main(["closure_comparison", "--run-dir", str(tmp_path), "--smp-binary", str(tmp_path / "unused")])
    assert observed[0].profile == "closure_comparison"
    assert len(observed[0].tasks) == 200


def test_old_short_simulation_profiles_are_rejected_instead_of_being_compatibility_aliases():
    with pytest.raises(SystemExit) as error:
        run.main(["epsilon", "--plan-only"])
    assert error.value.code == 2
