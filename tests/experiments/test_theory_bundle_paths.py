"""SQLite exports and historical CSV scientific IO survive relocation."""

import gzip
import json
from copy import deepcopy

import numpy as np
import pytest

from common.experiments.plans import freeze_plan
from common.io.json import atomic_json, sha
from common.io.records import content_fingerprint
from common.io.tables import csv_rows, write_rows
from common.runtime.failures import ProtocolError
from common.storage.documents import DocumentStore
from experiments.paper_theory.evidence import figures
from experiments.paper_theory.evidence.bundle import Bundle, export_raw
from experiments.paper_theory.evidence.storage import DATABASE, OBS_NAMESPACE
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


@pytest.fixture
def legacy_exported(exported, tmp_path):
    """A small schema-2 archive tests retained scientific CSV reading."""
    source, database, plan = exported
    output = tmp_path / "historical-csv"
    freeze_plan(output / "plan.json", plan)
    records, pairs = {}, {}

    def matrices(directory, arrays):
        result = {}
        for name, value in arrays.items():
            value = np.asarray(value, dtype=float)
            path = output / directory / (name + ".csv.gz")
            flat = value.ravel()
            write_rows(path, ["row", "v0", "v1", "v2"],
                       ([i // 3, *flat[i:i + 3], *([""] * max(0, 3-len(flat[i:i + 3])))]
                        for i in range(0, len(flat), 3)))
            result[name] = {"file": path.relative_to(output).as_posix(), "shape": list(value.shape), "width": 3}
        return result

    def frames(directory, values):
        keys = sorted({name for frame in values for name, value in frame.items() if np.asarray(value).ndim == 0})
        series = output / directory / "series.csv.gz"
        write_rows(series, ["frame", *keys], ([i, *[f.get(name, "") for name in keys]] for i, f in enumerate(values)))
        arrays = {}
        for name in sorted({name for f in values for name, value in f.items() if np.asarray(value).ndim}):
            selected = {i: np.asarray(f[name]) for i, f in enumerate(values) if name in f}
            path = output / directory / (name + ".csv.gz")
            write_rows(path, ["frame", "row", "v0", "v1", "v2"],
                       ([i, start // 3, *value.ravel()[start:start + 3],
                         *([""] * max(0, 3-len(value.ravel()[start:start + 3])))]
                        for i, value in selected.items() for start in range(0, value.size, 3)))
            arrays[name] = {"file": path.relative_to(output).as_posix(), "width": 3,
                            "shapes": {str(i): list(value.shape) for i, value in selected.items()}}
        return {"series": series.relative_to(output).as_posix(), "arrays": arrays}

    with Bundle(database) as bundle:
        measure, micro = plan["tasks"]
        with np.load(source / "measure/raw" / (measure["id"] + ".npz"), allow_pickle=False) as archive:
            ordinary, fields = {}, {}
            for name in archive.files:
                if name in ("metadata", "diagnostics"):
                    continue
                value = archive[name]
                if name.startswith(("snapshot_", "final_")) or value.ndim != 1:
                    fields[name] = value
                else:
                    ordinary[name] = value
            series = output / "data/measure/series.csv.gz"
            write_rows(series, list(ordinary), zip(*ordinary.values()))
            records[measure["id"]] = {"kind": "measure", "series": [series.relative_to(output).as_posix()],
                "arrays": matrices("data/measure", fields), "diagnostics": json.loads(str(archive["diagnostics"]))}
        record = bundle.record(micro)["result"]
        pair_id = bundle.manifest["records"][micro["id"]]["pair_id"]
        records[micro["id"]] = {**frames("data/micro", record["frames"]), "kind": "micro",
            "initial_hash": record["initial_hash"], "pair_id": pair_id}
        pairs[pair_id] = {**frames("data/pair", record["pair"]["frames"]),
                          "diagnostics": record["pair"]["diagnostics"],
                          "frames_fingerprint": content_fingerprint(record["pair"]["frames"])}
        manifest = {"schema": 2, "plan_fingerprint": plan["plan_fingerprint"], "records": records,
                    "pairs": pairs, "bindings": bundle.manifest["bindings"], "provenance": [],
                    "files": {p.relative_to(output).as_posix(): sha(p) for p in (output / "data").rglob("*.csv*")}}
    atomic_json(output / "data_manifest.json", manifest)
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
    dependencies = bundle.dependencies(plan["tasks"])
    assert dependencies.get("documents") or dependencies.get("files")


def test_published_export_contains_only_portable_declared_paths(exported, tmp_path):
    source, output, plan = exported
    manifest = json.loads((output / "data_manifest.json").read_text())
    assert manifest["database"] == "experiment.sqlite"
    assert "files" not in manifest
    assert all(len(name) == 64 and "/" not in name and "\\" not in name for name in manifest["documents"])
    relocated = tmp_path / "relocated"
    output.rename(relocated)
    source.rename(tmp_path / "disconnected")
    with Bundle(relocated) as bundle:
        assert_observations(bundle, plan)


def test_historical_windows_manifest_reads_local_authenticated_files_unchanged(legacy_exported):
    _, output, plan = legacy_exported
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


def test_legacy_archive_is_read_only_and_new_export_uses_a_database(legacy_exported, tmp_path):
    source, output, plan = legacy_exported
    old = windows_manifest(output)
    with pytest.raises(ProtocolError, match="storage format differs"):
        export_raw(source, output)
    assert json.loads((output / "data_manifest.json").read_text()) == old
    migrated = tmp_path / "new-database"
    export_raw(source, migrated)
    with Bundle(migrated) as bundle:
        assert bundle.manifest["schema"] == 3
        assert_observations(bundle, plan)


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
def test_path_compatibility_does_not_allow_escape_or_undeclared_files(legacy_exported, name):
    _, output, _ = legacy_exported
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


def test_legacy_table_keys_are_read_without_rewriting_or_skipping_hashes(legacy_exported):
    _, output, plan = legacy_exported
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
    assert analysis.has("probe")
    assert analysis.rows("probe", 0.4) == [dict(epsilon=0.4, value=1.0)]
    assert manifest_path.read_bytes() == before
    table.write_bytes(b"changed table")
    with pytest.raises(ProtocolError, match="analysis table changed"):
        figures.Analysis(output).rows("probe", 0.4)


@pytest.mark.parametrize("fixture", ["exported", "legacy_exported"])
def test_named_frame_fields_preserve_scalar_and_full_bool_reads_and_isolate_pair_cache(request, fixture):
    _, root, plan = request.getfixturevalue(fixture)
    task = next(task for task in plan["tasks"] if task["kind"] == "micro")
    with Bundle(root) as bundle:
        cache = {}
        scalar = bundle.record(task, fields=False, pair_cache=cache)["result"]
        selected = bundle.record(task, fields=frozenset({"rho"}), pair_cache=cache)["result"]
        full = bundle.record(task, fields=True, pair_cache=cache)["result"]
        for container in ("frames", "pair"):
            a, b, c = (result["frames"] if container == "frames" else result["pair"]["frames"]
                       for result in (scalar, selected, full))
            for plain, named, whole in zip(a, b, c):
                assert named.keys() == plain.keys() | ({"rho"} if "rho" in whole else set())
                assert "edge" not in named and "rho" not in plain
                for name in named:
                    np.testing.assert_array_equal(named[name], whole[name])


@pytest.mark.parametrize("fixture", ["exported", "legacy_exported"])
def test_unrequested_missing_edge_is_not_read_or_hashed_by_named_frame_selection(request, fixture):
    _, root, plan = request.getfixturevalue(fixture)
    task = next(task for task in plan["tasks"] if task["kind"] == "micro")
    with Bundle(root) as bundle:
        entry = bundle.manifest["records"][task["id"]]
        edge = entry["arrays"]["edge"]
        before = bundle.dependencies([task], fields=frozenset({"rho"}))
        if bundle.store is not None:
            with DocumentStore(root / DATABASE) as writer:
                with writer.connection:
                    writer.connection.execute("DELETE FROM documents WHERE namespace=? AND key=?",
                                              (OBS_NAMESPACE, edge["document"]))
            selected_refs = {ref["document"] for ref in bundle.document_refs(entry, fields=frozenset({"rho"}))}
            assert edge["document"] not in selected_refs
        else:
            (root / edge["file"]).unlink()
        selected = bundle.record(task, fields={"rho"})["result"]
        assert any("rho" in frame for frame in selected["frames"])
        assert bundle.dependencies([task], fields={"rho"}) == before
        with pytest.raises((ProtocolError, FileNotFoundError)):
            bundle.record(task, fields=True)
        # Unread array metadata is not a dependency; record identity is.
        entry["arrays"]["edge"] = {"unused": "different array metadata"}
        assert bundle.dependencies([task], fields={"rho"}) == before
        entry["initial_hash"] = "different recorded initialization"
        assert bundle.dependencies([task], fields={"rho"})["metadata"] != before["metadata"]


@pytest.mark.parametrize("fixture", ["exported", "legacy_exported"])
def test_selected_frame_field_tampering_and_shape_changes_are_rejected(request, fixture):
    _, root, plan = request.getfixturevalue(fixture)
    task = next(task for task in plan["tasks"] if task["kind"] == "micro")
    with Bundle(root) as bundle:
        entry = bundle.manifest["records"][task["id"]]
        declared = deepcopy(entry)
        first = next(iter(declared["arrays"]["rho"]["shapes"]))
        declared["arrays"]["rho"]["shapes"][first][0] += 1
        with pytest.raises(ProtocolError, match="shape"):
            bundle.frames(declared, fields={"rho"})
        rho = entry["arrays"]["rho"]
        if bundle.store is not None:
            with DocumentStore(root / DATABASE) as writer:
                with writer.connection:
                    writer.connection.execute("UPDATE documents SET body=? WHERE namespace=? AND key=?",
                                              ('"changed array"', OBS_NAMESPACE, rho["document"]))
        else:
            (root / rho["file"]).write_bytes(b"changed CSV")
    with Bundle(root) as bundle:
        with pytest.raises(ProtocolError, match="content changed"):
            bundle.record(task, fields={"rho"})
        with pytest.raises(ProtocolError, match="content changed"):
            bundle.dependencies([task], fields={"rho"})
