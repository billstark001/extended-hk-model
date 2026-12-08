"""Native builds resolve the explicitly selected checkout in private module files."""

import json
import re
import shutil
import subprocess

import pytest

from experiments.paper.main_scan.initial_activity import runtime


@pytest.mark.skipif(shutil.which("go") is None, reason="Go toolchain is unavailable")
def test_build_collector_tidies_selected_smp_floor_and_dependencies_without_rewriting_sources(tmp_path, monkeypatch):
    monkeypatch.setenv("GOTOOLCHAIN", "local")
    version = subprocess.check_output(["go", "version"], text=True)
    match = re.search(r"go(\d+)\.(\d+)", version)
    if match is None or tuple(map(int, match.groups())) < (1, 25):
        pytest.skip("selected-checkout fixture requires Go 1.25")

    native, micro, dependency = (tmp_path / name for name in ("native", "selected SMP", "dependency"))
    for directory in (native, micro / "contract", dependency):
        directory.mkdir(parents=True)
    (native / "go.mod").write_text(
        "module collector-fixture\n\ngo 1.24.1\n\nrequire (\n smp v0.0.0\n"
        " example.com/dependency v1.0.0 // indirect\n)\n\nreplace example.com/dependency => "
        + json.dumps(str(dependency)) + "\n"
    )
    (native / "go.sum").write_text("")
    (native / "main.go").write_text(
        'package main\nimport ("fmt"; "smp/contract")\nfunc main() { fmt.Print(contract.Version) }\n'
    )
    (micro / "go.mod").write_text("module smp\n\ngo 1.25\n\nrequire example.com/dependency v1.2.3\n")
    (micro / "go.sum").write_text("")
    (micro / "contract" / "version.go").write_text(
        'package contract\nimport "example.com/dependency"\nconst Version = "selected-SMP/" + dependency.Version\n'
    )
    (dependency / "go.mod").write_text("module example.com/dependency\n\ngo 1.21\n")
    (dependency / "version.go").write_text('package dependency\nconst Version = "1.2.3"\n')
    source_files = [path for source in (native, micro, dependency) for path in source.rglob("*") if path.is_file()]
    before = {path: path.read_bytes() for path in source_files}
    monkeypatch.setattr(runtime, "NATIVE", native)
    monkeypatch.setattr(runtime, "REPOSITORY_ROOT", tmp_path)
    monkeypatch.setattr(runtime, "git_fingerprint", lambda source: {"revision": "fixture"})

    destination = tmp_path / "generated"
    binary, binding = runtime.build_collector(destination, micro, base=tmp_path)

    assert subprocess.check_output([str(binary)], text=True) == "selected-SMP/1.2.3"
    selected = json.loads(subprocess.check_output(
        ["go", "mod", "edit", "-json", "-modfile", str(destination / "go.mod")], cwd=native, text=True
    ))
    assert selected["Go"] == "1.25"
    assert {item["Path"]: item["Version"] for item in selected["Require"]}["example.com/dependency"] == "v1.2.3"
    assert binding["micro_source"] == "selected SMP"
    assert binding["binary_sha256"] == runtime.sha(binary)
    assert before == {path: path.read_bytes() for path in source_files}
