"""Canonical study boundaries preserve frozen plans, records and scientific outputs."""
from experiments.paper.interventions.timing import study as timing_study, analysis as timing_analysis


import json
import subprocess

import pytest
from common.experiments.lifecycle import RunStatus

from ehk.domain import Rng, StageGate, freeze_plan, to_wire, RANKED_TIE_RULE
from tests.experiments.recommendation_fixtures import plan as fixture_plan
from common.io.json import atomic_json, fingerprint
from experiments.paper.interventions.staged_switching import analysis as staged_analysis
from experiments.paper.interventions.staged_switching import study as staged_study
from ehk.analysis.storage import StudyStore
from experiments.paper.sensitivity.recommender_variants import analysis, study

# Captured from the complete, unmodified plans before the package separation.
PLAN_FINGERPRINTS = {
    "staged": "83fbb8efcdd19767a01861a77469f024076f1f9c4d870156a69fa6b92b27cc78",
    "staged_timing": "1eda57d6d0bb51916b55417c906b570af048ba76b94fc68e789506a1ee820912",
}


@pytest.fixture(autouse=True)
def forbid_native_processes(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("compatibility checks must not launch a native process")

    monkeypatch.setattr(subprocess, "Popen", forbidden)


@pytest.mark.parametrize("profile", PLAN_FINGERPRINTS)
def test_current_tie_contract_changes_only_the_recorded_protocol(profile):
    plan = timing_study.make_plan(profile) if profile == "staged_timing" else staged_study.make_plan(profile)
    assert plan.protocol.ranked_tie_rule == RANKED_TIE_RULE
    assert plan.schema == 4 and plan.protocol.campaign is None
    historical = to_wire(plan)
    historical["schema"] = 3
    historical["protocol"]["campaign"] = {"order": ["staged", "recommender_variants", "staged_timing"],
        "max_native_workers": 6, "timing_requires": "core_stage_gate"}
    historical["protocol"].pop("ranked_tie_rule")
    assert fingerprint(historical) == PLAN_FINGERPRINTS[profile]
    assert fingerprint(plan) != PLAN_FINGERPRINTS[profile]


@pytest.mark.parametrize("profile,namespace", [("staged", 0), ("staged_timing", 1), ("recommender_variants", 2)])
def test_seed_namespaces_and_sensitivity_initializations_stay_frozen(profile, namespace):
    plan = study.make_plan() if profile == "recommender_variants" else (timing_study.make_plan(profile) if profile == "staged_timing" else staged_study.make_plan(profile))
    tasks = plan.tasks
    core = [task for task in tasks if task.sensitivity == "core"]
    assert len(core) == 432
    assert len({fingerprint(task.metadata.RNG) for task in core}) == 432
    initial = namespace << 40
    assert core[0].metadata.RNG == Rng(Algorithm="pcg64-dxsm-v1",
        Seed1=f"0x{0x45484B0000000000 + initial:016x}",
        Seed2=f"0x{0xB9B7B4FFFFFFFFFF - initial:016x}")
    for task in tasks:
        if task.sensitivity == "core":
            continue
        matched = next(other for other in core if other.replicate == task.replicate
                       and other.metadata.HKParams.Influence == .05
                       and other.metadata.HKParams.RewiringRate == .05
                       and other.metadata.HKParams.RepostRate == .1)
        assert task.metadata.RNG == matched.metadata.RNG








@pytest.mark.parametrize("passed", [False, True])
def test_staged_campaign_releases_timing_without_waiting_for_variants(tmp_path, monkeypatch, passed):
    binary = tmp_path / "binary"
    binary.write_bytes(b"fingerprint fixture")
    calls = []

    def run_staged(profile, directory, selected_binary, concurrency, **kwargs):
        assert profile != "recommender_variants"
        calls.append(profile)
        return RunStatus(planned=0, completed=0, missing=(), state="complete", records=())

    def unavailable_variants(*args, **kwargs):
        pytest.fail("staged campaign depends on the independent variants runner")

    monkeypatch.setattr(staged_study, "_preflight", lambda *args: None)
    monkeypatch.setattr(staged_study, "run_study", run_staged)
    monkeypatch.setattr(timing_study, "run_study", run_staged)
    monkeypatch.setattr(study, "run_study", unavailable_variants)
    monkeypatch.setattr(staged_analysis, "read_study", lambda *args: (fixture_plan(tasks=()), {}))
    monkeypatch.setattr(staged_analysis, "stage_gate", lambda *args: StageGate(
        passed=passed,n=0,mean=None,lo=None,hi=None,planned_core=0,completed_core=0,
        complete=True,minimum_effect=.05))
    outcomes = staged_study.run_campaign(tmp_path / "campaign", binary, 6)
    assert calls == ["staged", *(["staged_timing"] if passed else [])]
    assert set(outcomes) == {"staged", "staged_timing"}
    assert outcomes["staged_timing"].state == ("complete" if passed else "deferred")


def test_independent_variants_cli_prints_its_frozen_plan(monkeypatch, capsys):
    from experiments.paper.sensitivity.recommender_variants.study import main

    def forbidden(*args, **kwargs):
        pytest.fail("plan-only invoked a simulation or the staged campaign")

    monkeypatch.setattr(study, "run_study", forbidden)
    monkeypatch.setattr(staged_study, "run_campaign", forbidden)
    main(["--plan-only"])
    assert json.loads(capsys.readouterr().out) == to_wire(study.make_plan())


def test_independent_variants_cli_runs_without_stage_campaign(tmp_path, monkeypatch):
    from experiments.paper.sensitivity.recommender_variants.study import main

    calls = []
    directory, binary = tmp_path / "variants", tmp_path / "binary"
    expected = RunStatus(planned=0, completed=0, state="complete", missing=(), records=())

    def run_variants(*args):
        calls.append(args)
        return expected

    def forbidden(*args, **kwargs):
        pytest.fail("the independent implementation comparison invoked the staged campaign")

    monkeypatch.setattr(study, "run_study", run_variants)
    monkeypatch.setattr(staged_study, "run_campaign", forbidden)
    assert main([str(directory), "--smp-binary", str(binary), "--concurrency", "3"]) == expected
    assert calls == [(directory, binary, 3)]


@pytest.mark.parametrize("profile", ("staged", "staged_timing", "recommender_variants"))
def test_canonical_readers_reject_other_study_profiles_even_when_requested_explicitly(tmp_path, profile):
    plan = study.make_plan() if profile == "recommender_variants" else (timing_study.make_plan(profile) if profile == "staged_timing" else staged_study.make_plan(profile))
    plan.tasks = plan.tasks[:1]
    freeze_plan(tmp_path / "plan.json", plan)
    atomic_json(tmp_path / "runtime/binding.json", {"binary_sha256": "profile-boundary-fixture"})
    with StudyStore(tmp_path):
        pass
    owner = analysis if profile == "recommender_variants" else (timing_analysis if profile == "staged_timing" else staged_analysis)
    other = staged_analysis if profile == "recommender_variants" else analysis
    assert owner.read_study(tmp_path)[0].profile == profile
    with pytest.raises(ValueError, match="unexpected.*experiment|not an? .*study"):
        other.read_study(tmp_path)
    with pytest.raises(ValueError, match="unexpected.*experiment|not an? .*study"):
        other.read_study(tmp_path, profile)
    with pytest.raises(ValueError, match="profile"):
        other.study_tables(plan, {})


def test_stage_entry_rejects_implementation_comparison_before_scheduling(tmp_path):
    with pytest.raises(ValueError):
        staged_study.make_plan("recommender_variants")
    with pytest.raises(ValueError):
        staged_study.run_task("recommender_variants", tmp_path / "binary", tmp_path, {})
    with pytest.raises(ValueError):
        staged_study.run_study("recommender_variants", tmp_path, tmp_path / "binary", 1)
