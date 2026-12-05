"""Figure receipts resolve against their owner, including nested panel output."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

from common.io.json import atomic_json
from common.io.references import resolve_path
from ehk.domain import to_wire
from experiments.paper.interventions.staged_switching import compact_figures, manuscript, manuscript_table
from tests.experiments.test_recommendation_manuscript import _specs


def test_compact_and_panel_receipts_keep_their_own_bases_after_copy(tmp_path, monkeypatch):
    catalog = tmp_path / "catalog.json"
    atomic_json(catalog, {"schema": "ehk-catalog/v2", "datasets": {}, "repositories": {
        "model": {"root": str(Path(__file__).resolve().parents[2])}}})
    monkeypatch.setenv("EHK_CATALOG", str(catalog))
    original = tmp_path / "original"
    prepared, output, bundle = (original / name for name in ("prepared", "figures", "bundle"))
    bundle.mkdir(parents=True)
    specs = replace(_specs({}), core_completed=432, core_planned=432, completed=496, planned=496,
                    source_dataset="../bundle")
    atomic_json(prepared / "plot_data.json", to_wire(specs))
    monkeypatch.setattr(compact_figures, "policy_figure", lambda *args: ({}, []))
    monkeypatch.setattr(compact_figures, "bridge_figure", lambda *args: ({}, [], []))
    monkeypatch.setattr(compact_figures, "case_figure", lambda *args: ({}, []))
    compact_figures.render(prepared, output)

    monkeypatch.setattr(manuscript, "prepare", lambda *args: specs)
    atomic_json(output / "plot_data.json", to_wire(specs))
    atomic_json(output / "layout.json", manuscript.default_layout(specs))
    (output / "panels").mkdir()
    manuscript.render_panels(bundle, output)
    compact = json.loads((output / "figure_manifest.json").read_text())
    panels = json.loads((output / "panels/manifest.json").read_text())
    assert compact["reference_schema"] == panels["reference_schema"] == 2
    assert not Path(compact["renderer"]).is_absolute()

    moved = tmp_path / "relocated"
    shutil.copytree(original, moved)
    monkeypatch.chdir(tmp_path)
    assert resolve_path(compact["input"], base=moved / "figures") == moved / "prepared/plot_data.json"
    assert resolve_path(compact["source_dataset"], base=moved / "figures") == moved / "bundle"
    assert resolve_path(panels["portable_bundle"], base=moved / "figures/panels") == moved / "bundle"


def test_staged_table_cli_records_analysis_relative_to_receipt(tmp_path, monkeypatch):
    original = tmp_path / "original"
    analysis, output = original / "analysis", original / "tables"
    analysis.mkdir(parents=True)
    monkeypatch.setattr(manuscript_table, "read_table", lambda *args: object())
    monkeypatch.setattr(manuscript_table, "sensitivity_from_runs", lambda *args: [])
    monkeypatch.setattr(manuscript_table, "sensitivity_rows", lambda *args: [])
    monkeypatch.setattr(manuscript_table, "table_fingerprint", lambda *args: "fixed-content")
    manuscript_table.main(["--analysis", str(analysis), "--output", str(output)])
    receipt = json.loads((output / "staged_sensitivity.sources.json").read_text())
    assert receipt["reference_schema"] == 2
    moved = tmp_path / "relocated"
    shutil.copytree(original, moved)
    monkeypatch.chdir(tmp_path)
    assert resolve_path(receipt["source"]["analysis"], base=moved / "tables") == moved / "analysis"
