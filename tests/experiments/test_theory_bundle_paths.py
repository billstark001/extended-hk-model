"""CSV exports survive publication, relocation and historical Windows paths."""

import gzip
import json

import numpy as np
import pytest

from common.experiments.plans import freeze_plan
from common.io.json import atomic_json, sha
from common.runtime.failures import ProtocolError
from experiments.paper_theory.evidence import figures
from experiments.paper_theory.evidence.bundle import Bundle, csv_rows, export_raw, write_rows
from tests.experiments.test_theory_named_tasks import synthetic_records


@pytest.fixture
def exported(tmp_path):
    parameters = dict(bins=3, alpha=0.5, dt=1.0, horizon=1.0, degree=1.0, population=3, ratio=1.0)
    tasks = [
        dict(
            id=f"{kind}-fixture",
            kind=kind,
            parameters=parameters,
            roles=["fixture"],
            initial_seed=1,
            process_seed=2,
            branch=0,
        )
        for kind in ("measure", "micro")
    ]
    source, output = tmp_path / "source", tmp_path / "portable"
    plan = freeze_plan(source / "plan.json", dict(profile="synthetic", tasks=tasks))
    synthetic_records(source, plan)
    export_raw(source, output)
    return source, output, plan


def payload_paths(manifest):
    for entry in [*manifest["records"].values(), *manifest["pairs"].values()]:
        series = entry["series"]
        yield from series if isinstance(series, list) else [series]
        yield from (item["file"] for item in entry["arrays"].values())


def windows_manifest(output):
    """Recreate schema-1 files/entries emitted before the Windows path repair."""
    path = output / "data_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"] = {
        "data/" + name.removeprefix("data/").replace("/", "\\"): digest for name, digest in manifest["files"].items()
    }

    def staged(name):
        return "Z:\\disconnected\\analysis\\.csv-export-historical\\" + name.removeprefix("data/").replace("/", "\\")

    for entry in [*manifest["records"].values(), *manifest["pairs"].values()]:
        series = entry["series"]
        entry["series"] = [staged(name) for name in series] if isinstance(series, list) else staged(series)
        for item in entry["arrays"].values():
            item["file"] = staged(item["file"])
    path.write_text(json.dumps(manifest))
    return manifest


def assert_observations(bundle, plan):
    measure, micro = plan["tasks"]
    case = bundle.case(measure)
    assert case["final_rho"].shape == (3,)
    np.testing.assert_allclose(case["final_rho"], np.full(3, 1 / 3))
    record = bundle.record(micro)
    assert len(record["result"]["frames"]) == 3
    assert len(record["result"]["pair"]["frames"]) == 3
    assert bundle.dependencies(plan["tasks"])["files"]


def test_published_export_contains_only_portable_declared_paths(exported, tmp_path):
    source, output, plan = exported
    manifest = json.loads((output / "data_manifest.json").read_text())
    for name in [*manifest["files"], *payload_paths(manifest)]:
        assert name.startswith("data/") and "\\" not in name and ".csv-export-" not in name
    relocated = tmp_path / "relocated"
    output.rename(relocated)
    source.rename(tmp_path / "disconnected")
    assert_observations(Bundle(relocated), plan)


def test_historical_windows_manifest_reads_local_authenticated_files_unchanged(exported):
    _, output, plan = exported
    windows_manifest(output)
    path = output / "data_manifest.json"
    original = path.read_bytes()
    bundle = Bundle(output)
    assert_observations(bundle, plan)
    assert path.read_bytes() == original
    first = next(name for name in bundle.manifest["files"] if "final_edge" in name)
    bundle.path(first).write_bytes(b"changed CSV")
    with pytest.raises(ProtocolError, match="CSV content changed"):
        Bundle(output).dependencies(plan["tasks"])


def test_reexport_reuses_legacy_csvs_and_publishes_portable_names(exported):
    source, output, plan = exported
    old = windows_manifest(output)
    export_raw(source, output)
    manifest = json.loads((output / "data_manifest.json").read_text())
    assert manifest["reused_records"] == 2
    assert set(manifest["files"].values()) == set(old["files"].values())
    assert all(
        name.startswith("data/") and "\\" not in name and ".csv-export-" not in name for name in payload_paths(manifest)
    )
    assert_observations(Bundle(output), plan)


@pytest.mark.parametrize(
    "name",
    [
        "data/../plan.json",
        r"data\..\plan.json",
        "C:/elsewhere/data/file.csv",
        "C:/old/.csv-export-old/../plan.json",
        "C:/old/.csv-export-old/measure/undeclared.csv",
    ],
)
def test_path_compatibility_does_not_allow_escape_or_undeclared_files(exported, name):
    _, output, _ = exported
    with pytest.raises(ProtocolError):
        Bundle(output).path(name)


@pytest.mark.parametrize("suffix", [".csv", ".csv.gz"])
def test_csv_text_roundtrips_as_utf8(tmp_path, suffix):
    path = tmp_path / ("unicode" + suffix)
    text = "α² → 😀"
    write_rows(path, ["label"], [[text]])
    payload = path.read_bytes()
    if suffix.endswith(".gz"):
        payload = gzip.decompress(payload)
    assert text in payload.decode("utf-8")
    assert list(csv_rows(path)) == [{"label": text}]


def test_unicode_caption_uses_utf8(tmp_path, monkeypatch):
    monkeypatch.setattr(figures, "light_strokes", lambda *args, **kwargs: None)
    monkeypatch.setattr(figures, "save", lambda *args, **kwargs: None)
    captions = {}
    text = "α² → 😀"
    figures.finish(None, tmp_path, "figure", text, captions)
    assert (tmp_path / "figure.txt").read_bytes().decode("utf-8").splitlines() == [text]


def test_legacy_table_keys_are_read_without_rewriting_or_skipping_hashes(exported):
    _, output, plan = exported
    table = output / "tables" / "probe.csv"
    write_rows(table, ["epsilon", "value"], [[0.4, 1.0]])
    atomic_json(output / "report.json", dict(missing=[], completed=2, planned=2))
    atomic_json(
        output / "analysis_manifest.json",
        dict(
            plan_fingerprint=plan["plan_fingerprint"],
            data_manifest_sha256=sha(output / "data_manifest.json"),
            report_sha256=sha(output / "report.json"),
            tables={r"tables\probe.csv": sha(table)},
        ),
    )
    manifest_path = output / "analysis_manifest.json"
    before = manifest_path.read_bytes()
    analysis = figures.Analysis(output)
    assert analysis.has("probe.csv")
    assert analysis.rows("probe.csv", 0.4) == [dict(epsilon=0.4, value=1.0)]
    assert manifest_path.read_bytes() == before
    table.write_bytes(b"changed table")
    with pytest.raises(ProtocolError, match="analysis table changed"):
        figures.Analysis(output).rows("probe.csv", 0.4)
