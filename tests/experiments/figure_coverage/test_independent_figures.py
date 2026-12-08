"""Publication inputs render with a runtime ban on manuscript access."""

import gzip
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from common.io.references import resolve_path
from ehk.analysis.models import AnalysisProtocol
from ehk.analysis.records import StatisticsStore
from ehk.domain import to_wire
from ehk.metrics.protocol import metric_protocol
from experiments.paper.figure_inputs import read_plot_data
from experiments.paper.interventions.staged_switching.figure_models import (
    FigureLayout,
    PairedEffectRow,
    PanelSpecifications,
    PlotLayout,
    PlotStyle,
    PolicyPanel,
    Thresholds,
)
from experiments.paper.sensitivity.recommender_variants import variants_review
from tests.experiments.figure_coverage.run_without_manuscript import RejectPaperAPI, deny_manuscript
from tests.experiments.test_paper_document_figures import _record

ROOT = Path(__file__).resolve().parents[3]
GUARD = Path(__file__).with_name("run_without_manuscript.py")


def test_compressed_inputs_and_separate_output_without_manuscript(tmp_path):
    inputs, output = tmp_path / "inputs", tmp_path / "output"
    inputs.mkdir()
    rows = tuple(
        PairedEffectRow(
            task_id="synthetic",
            stage=stage,
            setting="synthetic",
            sensitivity="core",
            influence=0.1,
            rewiring=0.1,
            repost=0.0,
            replicate=0,
            epsilon=0.45,
            history=0,
            bridge_shown=0,
            cross_confident=0,
            updates=100,
            delta_separation=value,
            delta_excess=0.0,
        )
        for stage, value in (("early", -0.1), ("middle", 0.2), ("late", 0.0))
    )
    data = PanelSpecifications(
        schema=1,
        data_manifest_sha256="synthetic",
        completed=1,
        planned=1,
        core_completed=1,
        core_planned=1,
        source_dataset="synthetic",
        plan_fingerprint="synthetic",
        coverage=(),
        panels={"policy": PolicyPanel(title="Synthetic", settings=((0.1, 0.1),), rows=rows)},
        thresholds=Thresholds(separation=0.4, excess_concordance=0.1),
        comparison_unit="synthetic paired observations",
    )
    layout = PlotLayout(
        schema=1,
        style=PlotStyle(),
        figures={
            "staged_policy_effects": FigureLayout(
                width=5,
                height=3,
                rows=1,
                columns=1,
                left=0.15,
                right=0.8,
                bottom=0.18,
                top=0.8,
                hspace=0.1,
                wspace=0.1,
                panels=("policy",),
            )
        },
    )
    (inputs / "plot_data.json.gz").write_bytes(gzip.compress(json.dumps(to_wire(data)).encode(), mtime=0))
    (inputs / "layout.json").write_text(json.dumps(to_wire(layout)), encoding="utf-8")
    module = "experiments.paper.interventions.staged_switching.manuscript"
    result = subprocess.run(
        [sys.executable, str(GUARD), module, "compose", "--directory", str(inputs), "--output", str(output)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    manifest_path = output / "figure_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for key, expected in (("plot_data", inputs / "plot_data.json.gz"), ("layout", inputs / "layout.json")):
        assert not Path(manifest[key]).is_absolute() and "\\" not in manifest[key]
        assert resolve_path(manifest[key], base=manifest_path.parent).samefile(expected)
    for suffix in ("pdf", "svg", "png"):
        assert (output / "figures" / f"staged_policy_effects.{suffix}").stat().st_size > 1000
    _, saved = read_plot_data(inputs)
    assert saved["completed"] == 1
    assert not (inputs / "figures").exists()


def test_historical_factorial_cohort_and_paired_effects_are_separate():
    rows = []
    for task in ("a", "b"):
        for zeta, noise in variants_review.HISTORICAL_FACTORS:
            rows.append(
                dict(
                    task_id=task,
                    arm=f"z{zeta}s{noise}",
                    recommender="OpinionRandom",
                    zeta=zeta,
                    score_noise=noise,
                    start_separation=0.0,
                    start_excess=0.0,
                    sensitivity="core",
                    epsilon=0.45,
                    history=0,
                    setting="synthetic",
                    repost=0.0,
                    stage="full",
                    separation_change=0.02 * zeta + 0.03 * noise,
                    excess_change=0.01 * zeta,
                )
            )
        rows.append({**rows[-1], "arm": "OpinionM9", "recommender": "OpinionM9"})
    matched = variants_review._completed_20261120_runs(pd.DataFrame(rows))
    effects = variants_review._completed_20261120_factorial(matched)
    scope = effects[
        (effects.setting == "all") & (effects.repost == "all") & (effects.metric == "separation_change")
    ].set_index("contrast")
    assert set(scope.index) == set(variants_review.HISTORICAL_CONTRASTS)
    assert scope.loc["zeta_at_score_noise_0", "mean"] == pytest.approx(0.06)
    assert scope.loc["score_noise_at_zeta_4", "mean"] == pytest.approx(0.06)
    assert scope.loc["interaction", "mean"] == pytest.approx(0.0)
    assert scope.n.eq(2).all()


@pytest.mark.parametrize(
    "module,mode,prefix,stem",
    [
        ("sensitivity.confidence_boundary.plot", "epsilon", "s_eps_", "eps_select"),
        ("mechanisms.network_structure.closure_comparison", "replicate", "s_rep_", "replicate_zignani"),
    ],
)
def test_supplementary_renderers_accept_explicit_statistics_without_manuscript(tmp_path, module, mode, prefix, stem):
    database = tmp_path / "synthetic.sqlite"
    with StatisticsStore(database) as store:
        for index, tolerance in enumerate((0.1, 0.3, 0.45)):
            row = replace(
                _record(prefix + str(index), origin="synthetic"),
                tolerance=tolerance,
                recsys_type="Random",
                last_community_count=2,
                last_opinion_peak_count=2,
                triads=20.0,
            )
            store.put(row, analysis_id="synthetic", mode=mode, protocol=AnalysisProtocol(metrics=metric_protocol()))
    result = subprocess.run(
        [
            sys.executable,
            str(GUARD),
            "experiments.paper." + module,
            "--database",
            str(database),
            "--origin",
            "synthetic",
            "--analysis-id",
            "synthetic",
            "--output",
            str(tmp_path / "rendered"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "rendered/figures" / f"{stem}.pdf").stat().st_size > 1000


@pytest.mark.parametrize("event", ("open", "os.listdir", "os.scandir"))
def test_guard_rejects_windows_manuscript_paths(event):
    with pytest.raises(RuntimeError, match="manuscript file access"):
        deny_manuscript(event, ("D:\\Research\\EXTENDED-HK-MODEL-PAPER\\fig",))
    deny_manuscript(event, (7,))


def test_guard_rejects_api_imports():
    with pytest.raises(RuntimeError, match="paper_api import"):
        RejectPaperAPI().find_spec("paper_api.structure")
