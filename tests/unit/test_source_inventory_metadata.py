"""Source identities omit filesystem metadata and keep portable source keys."""
from types import SimpleNamespace

import smp_bindings

import common.numerics
import ehk.metrics
from common.io.json import fingerprint, sha
from ehk.analysis.statistics import analysis_protocol
from ehk.micro import bridge_collection, history, original
from experiments.paper.reposting.natural_evolution import study


def write(root, members):
    for member in members:
        path = root / member
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# isolated source fixture\n")


def add_metadata(root):
    write(root, ("._root.py", "nested/._child.py", "._directory/real.py",
                 "__MACOSX/real.py", "nested/__MACOSX/real.py", "nested/.DS_Store/real.py",
                 "__pycache__/cached.py"))
    (root / ".DS_Store").write_bytes(b"filesystem metadata")


def binding_tree(tmp_path, monkeypatch):
    root = tmp_path / "bindings"
    write(root, ("__init__.py", "record.py", "nested/reader.py"))
    monkeypatch.setattr(smp_bindings, "__file__", str(root / "__init__.py"))
    return root


def test_execution_provenance_uses_posix_keys_and_ignores_metadata_at_every_level(tmp_path, monkeypatch):
    root = tmp_path / "repository"
    expected = ("src/run.py", "src/nested/helper.py", "experiments/design.py")
    write(root, expected)
    binary = tmp_path / "smp"
    binary.write_bytes(b"fixture producer")
    monkeypatch.setattr(original, "git_fingerprint", lambda root: {"revision": "a" * 40,
                                                                 "working_tree_diff_sha256": "b" * 64})
    monkeypatch.setattr(original.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="fixture build info"))
    before = original.execution_provenance(binary, source_root=root)
    add_metadata(root / "src")
    add_metadata(root / "experiments")
    after = original.execution_provenance(binary, source_root=root)
    assert before.python_source_sha256 == after.python_source_sha256
    assert set(after.python_source_sha256) == set(expected)
    assert all("\\" not in name and ":" not in name for name in after.python_source_sha256)


def test_history_protocol_source_maps_ignore_appledouble_without_changing_method(tmp_path, monkeypatch):
    metrics, numerics = tmp_path / "metrics", tmp_path / "numerics"
    for root in (metrics, numerics):
        write(root, ("__init__.py", "measure.py"))
    monkeypatch.setattr(ehk.metrics, "__file__", str(metrics / "__init__.py"))
    monkeypatch.setattr(common.numerics, "__file__", str(numerics / "__init__.py"))
    before = history.history_measurement_protocol()
    for root in (metrics, numerics):
        add_metadata(root)
    assert history.history_measurement_protocol() == before


def test_analysis_protocol_binding_sources_ignore_appledouble(tmp_path, monkeypatch):
    root = binding_tree(tmp_path, monkeypatch)
    before = analysis_protocol().binding_sources
    add_metadata(root)
    assert analysis_protocol().binding_sources == before
    assert set(before) == {"__init__.py", "record.py"}


def test_probe_inputs_binding_identity_ignores_metadata_but_detects_real_changes(tmp_path, monkeypatch):
    root = binding_tree(tmp_path, monkeypatch)
    micro = tmp_path / "micro"
    write(micro, ("main.go", "go.mod", "go.sum"))
    monkeypatch.setattr(bridge_collection.subprocess, "check_output", lambda *args, **kwargs: "fixture go version")
    before = bridge_collection.probe_inputs(micro)
    add_metadata(root)
    assert bridge_collection.probe_inputs(micro) == before
    (root / "record.py").write_text("# changed scientific transport source\n")
    assert bridge_collection.probe_inputs(micro)["bindings"] != before["bindings"]


def test_natural_evolution_binding_check_uses_same_clean_recursive_inventory(tmp_path, monkeypatch):
    root = binding_tree(tmp_path, monkeypatch)
    expected = {path.relative_to(root).as_posix(): sha(path) for path in root.rglob("*.py")}
    binary = tmp_path / "smp-probe"
    binary.write_bytes(b"fixture producer")
    captured = []
    monkeypatch.setattr(study, "code_identity", lambda: {"reviewed": "source"})
    monkeypatch.setattr(study, "_transport_compatibility",
                        lambda manifest, source, bindings: captured.append(bindings))
    manifest = {"runtime": {"binary": binary.name, "sha256": sha(binary)}}
    study._check_binding(manifest, tmp_path)
    add_metadata(root)
    study._check_binding(manifest, tmp_path)
    assert captured == [fingerprint(expected), fingerprint(expected)]
    (root / "record.py").write_text("# changed scientific transport source\n")
    study._check_binding(manifest, tmp_path)
    assert captured[-1] != fingerprint(expected)
