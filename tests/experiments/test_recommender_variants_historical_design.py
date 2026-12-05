"""Source-only historical-design generation and bounded raw-free figure recovery."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from common.io.json import atomic_json, read_json
from ehk.analysis.storage import StudyStore
from ehk.domain import Binding, FullResult, freeze_plan, read_plan
from experiments.paper.sensitivity.recommender_variants import design, historical_design, study, variants_review
from experiments.paper.sensitivity.recommender_variants.plot import analyze
from tests.experiments.recommendation_fixtures import arm, exposure, point
from tools.paper_records.bundle import export_dataset


def test_recovered_source_design_is_explicit_and_does_not_change_current_protocol(tmp_path):
    plan = study.make_plan(design="completed-20261120")
    design.validate_plan(plan)
    assert plan.schema == 6 and len(plan.tasks) == 496
    assert len(design.variant_arms(plan.protocol)) == 9
    assert sum(len(design.variant_arms(plan.protocol, task)) for task in plan.tasks) == 4464
    assert plan.protocol.reference_horizon == 2048 and plan.protocol.fixed_horizon is True
    assert plan.protocol.variant_local_arms == {} and plan.protocol.ranked_tie_rule is None
    assert plan.tasks[0].metadata.RNG.Seed1 == "0x45484d0000000000"
    frozen = freeze_plan(tmp_path / "plan.json", plan)
    design.validate_plan(read_plan(tmp_path / "plan.json"))
    assert read_plan(tmp_path / "plan.json") == frozen
    with pytest.raises(ValueError, match="design changed"):
        design.validate_plan(replace(plan, protocol=replace(plan.protocol, fixed_horizon=False)))
    with pytest.raises(ValueError, match="design changed"):
        design.validate_plan(replace(plan, tasks=plan.tasks[:-1]))
    current = study.make_plan()
    assert current.schema == 5 and current.protocol.reference_horizon == 20000
    assert sum(len(design.variant_arms(current.protocol, task)) for task in current.tasks) == 7056


def test_historical_task_runner_preserves_the_nine_arms_and_fixed_horizon(tmp_path, monkeypatch):
    plan = study.make_plan(design="completed-20261120")
    binary = tmp_path / "bound.exe"
    binary.write_bytes(b"unit-test executable identity")
    seen = []

    def paired(binary, directory, task, phase, start, horizon, arms, **options):
        seen.append((horizon, arms, options))
        return {name: arm() for name in arms}

    monkeypatch.setattr(study.runtime, "paired", paired)
    result = study.run_task(binary, tmp_path, plan.tasks[0], protocol=plan.protocol)
    assert isinstance(result, FullResult) and len(result.arms) == 9
    assert seen[0][0] == 2048 and seen[0][2]["fixed_horizon"] is True
    assert set(seen[0][1]) == set(historical_design.arms())
    assert seen[0][2]["parameters"]["OpinionRandomZeta4Noise2"].OpRandomNoiseStd == 2
    monkeypatch.setattr(
        historical_design.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(
            returncode=0, stdout=f"{binary}: go1.test\n\tbuild\tvcs.revision=fresh-runtime\n"
        ),
    )
    info = historical_design.bind_producer(plan, tmp_path / "runtime", binary)
    receipt = read_json(tmp_path / "runtime/historical_design_provenance.json")
    assert "fresh-runtime" in info and receipt["design_source"] == historical_design.SOURCE
    assert receipt["historical_runtime_equivalence_claimed"] is False
    assert receipt["historical_observations_reused"] is False


def test_four_synthetic_records_complete_the_new_analysis_bundle_prepare_compose_chain(tmp_path, monkeypatch, capsys):
    """Two cells and two seeds exercise real SQLite/export/render boundaries, never SMP."""
    dataset = tmp_path / "new-historical-design"
    plan = freeze_plan(dataset / "plan.json", study.make_plan(design="completed-20261120"))
    selected = [
        task
        for task in plan.tasks
        if task.setting in ("al05_q05_e45_kh0", "al01_q30_e45_kh0")
        and task.metadata.HKParams.RepostRate == 0.1
        and task.replicate in (0, 1)
    ]
    assert len(selected) == 4
    registry = design.variant_arms(plan.protocol)
    binding = Binding(
        binary_sha256="fresh-test-producer", arm_binary_sha256=dict.fromkeys(registry, "fresh-test-producer")
    )
    atomic_json(dataset / "runtime/binding.json", binding)
    with StudyStore(dataset) as store:
        for task in selected:
            observations = {}
            for name, configuration in registry.items():
                params = task.metadata.RecSysParams.with_overrides(configuration.parameters)
                relative = f"raw/{task.id}/full/{name}"
                directory = dataset / relative
                directory.mkdir(parents=True)
                for filename in ("metadata.json", "trajectory.json", "events.db", "finished.txt"):
                    (directory / filename).write_text("synthetic unit-test raw presence only")
                shift = 0.02 * params.Steepness + 0.015 * params.OpRandomNoiseStd + 0.001 * task.replicate
                endpoints = (
                    point(0, separation=0.2, excess=0.02),
                    point(
                        2048,
                        separation=0.3 + shift,
                        excess=0.07 + shift / 2,
                        counters=replace(
                            exposure(), updates=100, requested=1000, recommended=900, rewires=3, absolute_shift=0.1
                        ),
                    ),
                )
                observations[name] = arm(endpoints=endpoints, raw_record=relative, binary_sha256="fresh-test-producer")
            store.put_task(task, FullResult(arms=observations), plan=plan, binding=binding)
    report = analyze(dataset, tmp_path / "tables", make_figures=False)
    capsys.readouterr()
    assert report.completed == 4 and report.planned == 496 and not report.complete
    factorial = pd.read_csv(tmp_path / "tables/factor_effects.csv")
    assert set(factorial.contrast) == set(historical_design.FACTORIAL_CONTRASTS)
    full = factorial[
        (factorial.setting == "all") & (factorial.repost == "all") & (factorial.metric == "separation_change")
    ].set_index("contrast")
    assert full.loc["zeta_at_score_noise_0", "mean"] == pytest.approx(0.06)
    assert full.loc["score_noise_at_zeta_1", "mean"] == pytest.approx(0.03)
    assert full.loc["interaction", "mean"] == pytest.approx(0, abs=1e-14)
    bundle = tmp_path / "bundle"
    exported = export_dataset(dataset, bundle, require_complete=False)
    capsys.readouterr()
    assert exported.completed == 4 and exported.planned == 496
    prepared = tmp_path / "prepared"
    with pytest.raises(ValueError, match="requires --design completed-20261120"):
        variants_review.prepare(bundle, prepared)
    coverage = variants_review.prepare(bundle, prepared, design="completed-20261120")
    assert coverage.matched == 4 and coverage.planned == 496
    payload = read_json(prepared / "plot_data.json")
    assert payload["schema"] == 1 and len(payload["arms"]) == 5
    from common.io.references import resolve_path
    from experiments.paper.sensitivity.recommender_variants import manuscript_table

    endpoint_sources = {}
    monkeypatch.setattr(
        manuscript_table, "write_endpoint_table", lambda runs, output, *, sources: endpoint_sources.update(sources)
    )
    variants_review.prepare(bundle, prepared, design="completed-20261120", manuscript_table=True)
    assert endpoint_sources["path_base"] == "manifest"
    assert not Path(endpoint_sources["bundle"]).is_absolute()
    assert resolve_path(endpoint_sources["bundle"], base=prepared) == bundle
    layout = Path(variants_review.__file__).parent / "frozen_20261120/layout.json"
    (prepared / "layout.json").write_bytes(layout.read_bytes())
    dataset.rename(tmp_path / "disconnected-observations")
    bundle.rename(tmp_path / "disconnected-bundle")
    monkeypatch.setattr(
        variants_review.shared_bundle,
        "read_bundle_manifest",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("compose must use prepared tables only")),
    )
    output = tmp_path / "figures"
    variants_review.compose(prepared, output=output)
    assert (output / "figures/core_e45_kh0_summary.pdf").is_file()
    assert (output / "figures/core_e45_kh0_cells.png").is_file()
    assert (output / "figure_manifest.json").is_file()
