"""A reviewed legacy source graph resumes one real bounded P/E measurement."""

import json
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

from common.io.json import atomic_json, fingerprint, sha
from common.storage.documents import DocumentStore
from ehk.analysis.models import AnalysisOptions
from ehk.analysis.records import ScenarioStatistics, StatisticsStore
from ehk.analysis.statistics import analysis_protocol
from ehk.micro.persistent import observe_persistent
from ehk.micro.scenarios import create_scenario_metadata, reproducible_metadata
from experiments.paper.validation.pathway_metrics import collection as core
from experiments.paper.validation.pathway_metrics import study
from experiments.paper.validation.pathway_metrics.alignment.portability import compatible_source_hashes


@pytest.fixture(scope="module")
def binaries(tmp_path_factory):
    root = Path(__file__).resolve().parents[4] / "social-media-models"
    output = tmp_path_factory.mktemp("portable-collector-native")
    results = []
    for command in ("smp", "smp-probe"):
        binary = output / (command + ".exe")
        subprocess.run(["go", "build", "-o", str(binary), "./cmd/" + command], cwd=root, check=True)
        results.append(binary)
    return results


def test_reviewed_source_graph_resumes_one_legacy_path_without_rewriting_existing_result(
    tmp_path, binaries, monkeypatch
):
    native, probe = binaries
    root = tmp_path / "data"
    primary = root / "primary.sqlite"
    comparison = root / "observations.sqlite"
    directory = root / "study"
    protocol = analysis_protocol(AnalysisOptions(endpoint_complement=True))
    identities = []
    for index, name in enumerate(("one", "two")):
        metadata = reproducible_metadata(
            create_scenario_metadata(name, max_sim_step=16),
            ("portable-collector", index),
            node_count=24,
            follow_count=4,
        )
        observed = observe_persistent(native, root / "raw", metadata, [0, 16])
        source = core.source_identity(observed.run_directory)
        row = ScenarioStatistics(
            name=name,
            origin="fixture",
            step=16,
            complete=True,
            metric_revision=core.METRIC_REVISION,
            endpoint_complement=True,
            pathway_integral=0.5,
            p_index=np.array([0.7]),
            g_index=np.array([0.8]),
            h_index=np.array([0.9]),
            last_opinion_peak_count=2,
        )
        with StatisticsStore(primary) as store:
            store.put(
                row, analysis_id="analysis", mode="gradation", metadata=metadata, source=source, protocol=protocol
            )
        identities.append(core.RunIdentity("fixture", name))
    selection = root / "selection.json"
    atomic_json(selection, {"schema": 1, "tasks": [asdict(value) for value in identities]})
    study.prepare(directory, primary, "analysis", selection, comparison, probe, expected_runs=2)
    current = study.load_manifest(directory)
    new_sources = current.protocol.source_sha256
    wrappers = {
        "model/experiments/paper/validation/pathway_metrics/primary_sources.py",
        "model/src/ehk/analysis/locations.py",
        "model/src/ehk/analysis/records.py",
    }
    # This synthetic old protocol has the same scientific/probe sources, before
    # the three explicitly reviewed input-location wrappers were inventoried.
    old_sources = {key: value for key, value in new_sources.items() if key not in wrappers}
    legacy = replace(current.protocol, schema=1, probe_binary=str(probe), source_sha256=old_sources)
    legacy_id = core.protocol_digest(legacy)
    compatibility = tmp_path / "reviewed-sources.json"
    atomic_json(
        compatibility,
        {
            "schema": 1,
            "sources": [],
            "source_sets": [
                {
                    "reason": "transport-only",
                    "old": old_sources,
                    "new": new_sources,
                    "old_fingerprint": fingerprint(old_sources),
                    "new_fingerprint": fingerprint(new_sources),
                }
            ],
        },
    )
    monkeypatch.setenv("EHK_SOURCE_COMPATIBILITY", str(compatibility))
    assert compatible_source_hashes(old_sources, new_sources) == sha(compatibility)
    with pytest.raises(ValueError):
        compatible_source_hashes(old_sources, {**new_sources, "model/src/unreviewed.py": "0" * 64})
    with pytest.raises(ValueError):
        compatible_source_hashes(
            old_sources, {key: value for key, value in new_sources.items() if not key.endswith("/metrics/pathway.py")}
        )
    references = core.load_primary(primary, "analysis", identities, base=directory, reference_schema=1)
    value = json.loads((directory / "study.json").read_text())
    value.update(
        schema=1,
        primary_database=str(primary),
        comparison_database=str(comparison),
        protocol=asdict(legacy),
        protocol_id=legacy_id,
        legacy_primary_databases=None,
    )
    value.pop("primary_databases")
    for task, reference in zip(value["tasks"], references, strict=True):
        task.update(
            reference_schema=1,
            primary_sha256=core.primary_digest(reference),
            raw_directory=reference.raw_directory,
            result_key=core.result_key(legacy_id, reference),
        )
    value["manifest_sha256"] = fingerprint({key: item for key, item in value.items() if key != "manifest_sha256"})
    atomic_json(directory / "study.json", value)
    first = core.measure(references[0], legacy, legacy_id, base=directory)
    assert first.state == "complete", first.error
    key = core.result_key(legacy_id, references[0])
    with DocumentStore(comparison) as store:
        store.put(core.NAMESPACE, key, first)
        saved = store.connection.execute(
            "select body,updated_ns from documents where namespace=? and key=?", (core.NAMESPACE, key)
        ).fetchone()
    manifest_before = sha(directory / "study.json")
    actual = study.collect(directory, resume=True, concurrency=1)
    assert actual["complete"] == 2 and actual["missing"] == actual["invalid"] == actual["failed"] == 0
    assert sha(directory / "study.json") == manifest_before
    with DocumentStore(comparison, readonly=True) as store:
        assert (
            store.connection.execute(
                "select body,updated_ns from documents where namespace=? and key=?", (core.NAMESPACE, key)
            ).fetchone()
            == saved
        )
        second = store.get(core.NAMESPACE, core.result_key(legacy_id, references[1]))
    assert second["protocol_id"] == legacy_id
    assert second["execution"]["protocol_id"] != legacy_id
    assert second["execution"]["reviewed_source_compatibility_sha256"] == sha(compatibility)
