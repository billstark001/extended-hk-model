"""Bounded saved-observation exports, with the two studies' cohorts kept separate."""

import json
import shutil
import sqlite3

import pandas as pd
import pytest

from common.io.json import sha
from common.io.references import resolve_path
from ehk.analysis.storage import write_table
from experiments.paper.interventions.staged_switching import design as staged_design
from experiments.paper.interventions.staged_switching import manuscript_table as staged
from experiments.paper.sensitivity.recommender_variants import historical_design
from experiments.paper.sensitivity.recommender_variants import manuscript_table as variants


@pytest.fixture
def variant_runs():
    rows = []
    factors = {"OpinionRandom": (1, 2), "OpinionRandomZeta1Noise0": (1, 0),
               "OpinionRandomZeta4Noise0": (4, 0), "OpinionRandomZeta4Noise2": (4, 2)}
    for task in historical_design.generate_tasks():
        hk = task.metadata.HKParams
        for index, arm in enumerate(variants.ARMS):
            zeta, noise = factors.get(arm, (float("nan"), float("nan")))
            rows.append(dict(task_id=task.id, sensitivity=task.sensitivity, epsilon=hk.Tolerance,
                             history=task.metadata.PostRetainCount, influence=hk.Influence,
                             rewiring=hk.RewiringRate, repost=hk.RepostRate, stage="full", arm=arm,
                             start_step=0, end_step=2048, zeta=zeta, score_noise=noise,
                             end_separation=(index + 1) / 10 if task.sensitivity == "core" else .99,
                             end_excess=.2, outcome="consensus" if task.replicate == 0 else "two groups",
                             pathway={0: "PbS", .1: "SbP", .25: "simultaneous"}[hk.RepostRate]))
    return pd.DataFrame(rows)


@pytest.fixture
def staged_runs():
    rows = []
    for task in staged_design.generate_tasks():
        hk = task.metadata.HKParams
        for stage in staged_design.STAGES:
            arms = ["hold", "switch"]
            if stage == "late":
                arms += ["bridge"] + (["hide_reposts"] if hk.RepostRate > 0 else [])
            for arm in arms:
                rows.append(dict(task_id=task.id, sensitivity=task.sensitivity, epsilon=hk.Tolerance,
                                 history=task.metadata.PostRetainCount, influence=hk.Influence,
                                 rewiring=hk.RewiringRate, repost=hk.RepostRate, stage=stage, arm=arm,
                                 reference_steps=2048, start_step=128, end_step=640,
                                 start_separation=.1, start_excess=.02,
                                 end_separation={"hold": .2, "switch": .3, "bridge": .25,
                                                 "hide_reposts": .4}[arm]))
    return pd.DataFrame(rows)


def test_endpoint_table_uses_core_endpoints_and_balanced_pathway_denominators(variant_runs, tmp_path):
    rows = variants.endpoint_rows(variant_runs)
    assert len(rows) == 9
    assert rows[0] == ["Opinion", "--", "--", ".100", ".200", "27", "16", "16"]
    assert rows[4][:3] == ["OpinionRandom", "1", "2"]
    path = variants.write_endpoint_table(variant_runs, tmp_path, sources={"fixture": "saved measurements"})
    text = path.read_text()
    assert text.startswith(r"\begin{tabular}") and "caption" not in text
    assert "Opinion & -- & -- & .100 & .200 & 27 & 16 & 16" in text
    provenance = json.loads(path.with_suffix(".sources.json").read_text())
    assert provenance["endpoint_states_per_arm"] == 432
    assert provenance["balanced_pathway_states_per_arm"] == 48


def test_endpoint_export_rejects_new_designs_and_partial_or_ambiguous_inputs(variant_runs):
    modern = variant_runs.copy()
    modern.loc[modern.arm.eq("OpinionRandom"), "arm"] = "OpinionRandomZeta1Noise0.1"
    with pytest.raises(ValueError, match="historical nine arms"):
        variants.endpoint_rows(modern)
    long_run = variant_runs.copy()
    long_run["end_step"] = 20000
    with pytest.raises(ValueError, match="fixed 2048"):
        variants.endpoint_rows(long_run)
    with pytest.raises(ValueError, match="496 matched"):
        variants.endpoint_rows(variant_runs.iloc[1:])
    changed = variant_runs.copy()
    changed.loc[changed.arm.eq("OpinionRandom"), "score_noise"] = .1
    with pytest.raises(ValueError, match="historical 2-by-2"):
        variants.endpoint_rows(changed)


def test_staged_reaggregates_saved_endpoints_using_each_contrast_control(staged_runs, tmp_path):
    summary = staged.sensitivity_from_runs(staged_runs)
    assert len(summary) == 5
    assert [(r["epsilon"], r["history"]) for r in summary] == list(staged.CONDITIONS)
    assert summary[0]["early_switch"]["mean"] == pytest.approx(.1)
    assert summary[0]["bridge"]["mean"] == pytest.approx(-.05)
    assert summary[0]["hide_reposts"]["mean"] == pytest.approx(.1)
    canonical = tmp_path / "canonical"
    write_table(canonical, "runs.csv.gz", staged_runs)
    staged.main(["--analysis", str(canonical), "--output", str(tmp_path / "table")])
    text = (tmp_path / "table/staged_sensitivity.tex").read_text()
    assert ".45 & 0 & $.1000$ & $.1000$ & $.1000$ & $-.0500$ & $.1000$" in text
    assert text.startswith(r"\begin{tabular}") and "caption" not in text


def test_staged_requires_complete_and_matched_branches(staged_runs):
    changed = staged_runs.copy()
    central_switch = (changed.influence.eq(.05) & changed.rewiring.eq(.05) & changed.repost.eq(.1)
                      & changed.arm.eq("switch") & changed.stage.eq("early"))
    changed.loc[central_switch, "start_separation"] = .11
    with pytest.raises(ValueError, match="checkpoint"):
        staged.sensitivity_from_runs(changed)
    with pytest.raises(ValueError, match="complete planned branches"):
        staged.sensitivity_from_runs(staged_runs.iloc[1:])


def test_missing_staged_canonical_table_does_not_fall_back_to_csv(staged_runs, tmp_path):
    source = tmp_path / "csv-only"
    source.mkdir()
    staged_runs.to_csv(source / "runs.csv", index=False)
    with pytest.raises(sqlite3.OperationalError):
        staged.main(["--analysis", str(source), "--output", str(tmp_path / "must-fail")])
    summary = staged.sensitivity_from_runs(staged_runs)
    summary[0]["early_switch"]["n"] = 15
    with pytest.raises(ValueError, match="16 paired"):
        staged.sensitivity_rows(summary)


@pytest.mark.parametrize("mean,display", [
    (-0.002249999999999995, "$-.0022$"),
    (-0.04774999999999999, "$-.0477$"),
    (0.017749999999999988, "$.0177$"),
])
def test_staged_preserves_supplied_means_at_display_rounding_boundaries(mean, display):
    summary = [dict(epsilon=e, history=h, **{key: dict(n=16, mean=0.)
               for _, _, _, key in staged.CONTRASTS}) for e, h in staged.CONDITIONS]
    summary[0]["early_switch"]["mean"] = mean
    assert staged.sensitivity_rows(summary)[0][2] == display
    assert summary[0]["early_switch"]["mean"] == mean


def test_endpoint_source_receipt_is_owned_by_its_manifest_after_relocation(variant_runs, tmp_path, monkeypatch):
    original = tmp_path / "original"
    original.mkdir()
    source = original / "saved/runs.csv"
    source.parent.mkdir()
    variant_runs.to_csv(source, index=False)
    output = original / "table"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    variants.main(["--runs-csv", str(source), "--output", str(output)])
    moved = tmp_path / "different-root"
    shutil.copytree(original, moved)
    source.write_text("changed original", encoding="utf-8")
    receipt = moved / "table" / (variants.STEM + ".sources.json")
    provenance = json.loads(receipt.read_text(encoding="utf-8"))
    assert provenance["path_schema"] == 2 and provenance["path_base"] == "manifest"
    resolved = resolve_path(provenance["source"]["runs_csv"], base=receipt.parent)
    assert resolved == moved / "saved/runs.csv"
    assert sha(resolved) == provenance["source"]["sha256"]
