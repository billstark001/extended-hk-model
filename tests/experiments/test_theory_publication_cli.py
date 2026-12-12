"""Publication selection remains offline and keeps direct observation receipts."""

import json

import numpy as np

from common.experiments.plans import freeze_plan
from common.io.records import read_record, write_record
from experiments.paper_theory.__main__ import main
from experiments.paper_theory.evidence.analyze import analyze
from experiments.paper_theory.evidence.bundle import Bundle, export_raw
from experiments.paper_theory.evidence.design import design
from experiments.paper_theory.evidence.publication import parse_parameters
from experiments.paper_theory.evidence.selection import ExperimentSelection
from tests.experiments.test_theory_composition import source
from tests.experiments.test_theory_named_tasks import synthetic_records


def test_explicit_publication_layout_selects_one_rule_without_running_a_solver(tmp_path, monkeypatch):
    plan = design("smoke_recommendation", selection=ExperimentSelection(
        parts=("measure",), parameters={"horizon": .08},
        where={"recommender": ("random",), "ratio": (.25, 2.)},
    ))
    raw, bundle, output = (tmp_path / name for name in ("raw", "bundle", "figures"))
    freeze_plan(raw / "plan.json", plan)
    synthetic_records(raw, plan)
    analyze(raw, bundle)
    before = (raw / "plan.json").read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("offline publication plotting executed a scientific solver")

    monkeypatch.setattr("common.runtime.process.run_binary", forbidden)
    monkeypatch.setattr("common.runtime.process.run_jsonl", forbidden)
    main(["plot", "--run-dir", str(bundle), "--output-dir", str(output),
          "--figure", "recommendation", "--plot-set", 'dynamics="hk"'])
    manifest = json.loads((bundle / "figure_manifest.json").read_text())
    assert (output / "recommendation.pdf").is_file()
    assert not list(output.glob("energy_*.pdf"))
    assert manifest["layouts"]["recommendation"]["parameters"]["dynamics"] == "hk"
    assert manifest["font"]["font.serif"][0] == "STIXGeneral"
    assert manifest["inputs"]
    assert (raw / "plan.json").read_bytes() == before
    assert parse_parameters(['initial_specification="law-a"', "bins=241"]) == {
        "initial_specification": "law-a", "bins": 241,
    }


def test_general_energy_only_publication_retains_its_direct_csv_input_hashes(tmp_path):
    raw, _ = source(tmp_path, "micro", ["micro"])
    bundle, output = tmp_path / "bundle", tmp_path / "figures"
    analyze(raw, bundle)
    main(["plot", "--run-dir", str(bundle), "--output-dir", str(output)])
    manifest = json.loads((bundle / "figure_manifest.json").read_text())
    assert not manifest["layouts"]
    assert manifest["inputs"]
    assert "exploration.py" in manifest["renderer_sources"]
    assert list(output.glob("energy_*.pdf"))


def test_terminal_continuous_microscopic_opinions_survive_portable_export(tmp_path):
    raw, tasks = source(tmp_path, "micro", ["micro"])
    task = tasks[0]
    path = raw / "micro" / "raw" / (task["id"] + ".msgpack.lz4")
    record = read_record(path)
    opinions = np.linspace(-.8, .8, task["parameters"]["population"])
    record["result"]["frames"][-1]["microscopic_opinions"] = opinions
    write_record(path, task, record["result"])
    output = tmp_path / "portable"
    export_raw(raw, output)
    restored = Bundle(output).record(task)["result"]["frames"]
    np.testing.assert_array_equal(restored[-1]["microscopic_opinions"], opinions)
    assert all("microscopic_opinions" not in frame for frame in restored[:-1])
