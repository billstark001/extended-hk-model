"""Source-only manuscript designs and platform-independent launch contracts.

These checks freeze designs or use mocked lifecycle callbacks. They neither
read historical scientific records nor execute a solver.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from common.experiments.lifecycle import Workflow
from common.experiments.plans import freeze_plan
from common.io.json import fingerprint
from experiments.paper_theory import __main__ as cli
from experiments.paper_theory import study
from experiments.paper_theory.evidence import bindings, manuscript_design
from experiments.paper_theory.evidence import design as designs
from experiments.paper_theory.evidence.fresh_reads import FreshReadPolicy

MANUSCRIPT = "manuscript_20261012"
SMOKE = "manuscript_20261012_smoke"
EXPECTED = {
    MANUSCRIPT: (
        "main",
        1884,
        {"measure": 828, "micro": 1056},
        "7601b36253f6510e794abd24bfdabee9f19af00b2ae08829f31e30efecaf2cef",
    ),
    SMOKE: (
        "main_smoke",
        162,
        {"measure": 82, "micro": 80},
        "b4c1f79d99304e4ce9889406744f20dc8efc222bdcab717a370cb6d29e2c20c6",
    ),
}


@pytest.mark.parametrize("profile", (MANUSCRIPT, SMOKE))
def test_manuscript_blueprints_reproduce_exact_design_without_data_or_git(profile, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("source-only design tried to read data or recover a historical checkout")

    def code_only(original):
        def read(path, *args, **kwargs):
            if path.suffix not in (".py", ".pyc") or {"artifacts", "extended-hk-model-paper"} & set(path.parts):
                forbidden()
            return original(path, *args, **kwargs)

        return read

    for name in ("read_text", "read_bytes", "open"):
        monkeypatch.setattr(Path, name, code_only(getattr(Path, name)))
    for name in ("run", "Popen", "check_output"):
        monkeypatch.setattr(subprocess, name, forbidden)
    payload = manuscript_design.design(smoke=profile == SMOKE)
    saved_profile, count, kinds, digest = EXPECTED[profile]
    assert payload["profile"] == saved_profile
    assert len(payload["tasks"]) == len({task["id"] for task in payload["tasks"]}) == count
    assert Counter(task["kind"] for task in payload["tasks"]) == kinds
    assert fingerprint(payload) == digest


def test_historical_blueprint_is_separate_from_current_main():
    current = designs.design("main")
    assert len(current["tasks"]) == 2124
    assert Counter(task["kind"] for task in current["tasks"]) == {"measure": 840, "micro": 1056, "pair": 228}
    assert fingerprint(current) != EXPECTED[MANUSCRIPT][3]
    assert MANUSCRIPT in designs.PROFILES and SMOKE in designs.PROFILES
    for profile in (MANUSCRIPT, SMOKE):
        assert designs.design(profile) == manuscript_design.design(smoke=profile == SMOKE)
        assert designs.is_smoke(profile) is (profile == SMOKE)
        assert set(designs.topics(profile)) == {"recommendation", "scaling", "numerics", "matched", "population"}


@pytest.mark.parametrize("profile", (MANUSCRIPT, SMOKE))
def test_cli_plans_new_owner_name_with_original_immutable_payload(tmp_path, monkeypatch, profile):
    def forbidden(*args, **kwargs):
        raise AssertionError("planning invoked a native build or scientific execution")

    monkeypatch.setattr(study.TheoryStudy, "build", forbidden)
    monkeypatch.setattr(study.TheoryStudy, "run", forbidden)
    result = cli.main(["plan", "--profile", profile, "--work-dir", str(tmp_path)])
    directory = tmp_path / "evidence" / profile
    assert result["profile"] == EXPECTED[profile][0]
    assert result["plan_fingerprint"] == EXPECTED[profile][3]
    expected_files = {"plan.json", "measure/design.json", "micro/design.json"}
    assert {path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()} == expected_files
    before = {path: path.read_bytes() for path in directory.rglob("*") if path.is_file()}
    resumed = study.plan(directory, profile, resume=True)
    assert resumed == result
    assert all(path.read_bytes() == value for path, value in before.items())


@pytest.mark.parametrize("profile,current", ((MANUSCRIPT, "main"), (SMOKE, "main_smoke")))
def test_restored_owner_rejects_the_changed_current_design_on_resume(tmp_path, profile, current):
    directory = tmp_path / profile
    freeze_plan(directory / "plan.json", designs.design(current))
    before = (directory / "plan.json").read_bytes()
    with pytest.raises(ValueError):
        study.plan(directory, profile, resume=True)
    assert (directory / "plan.json").read_bytes() == before


@pytest.mark.parametrize("profile", (MANUSCRIPT, SMOKE))
def test_reproduction_contract_distinguishes_saved_design_from_current_runtime(profile):
    contract = designs.reproduction_contract(profile)
    text = json.dumps(contract, sort_keys=True).lower()
    assert EXPECTED[profile][3] in text
    assert "current-production" in text
    assert "405d0c9" in text
    assert designs.reproduction_contract("main") is None


def _settings_args(tmp_path, *, profile=SMOKE):
    return SimpleNamespace(
        resume=False,
        profile=profile,
        backend=None,
        horizon=None,
        meso_root=tmp_path / "mesoscopic-code",
        micro_root=tmp_path / "microscopic-code",
    )


def test_windows_default_backend_does_not_call_unix_uname(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Windows launch called os.uname")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "uname", forbidden, raising=False)
    monkeypatch.setattr(bindings, "source_manifest", lambda root: {"model.go": "a" * 64})
    monkeypatch.setattr(bindings, "engine_manifest", lambda root: {"main.go": "b" * 64})
    args = _settings_args(tmp_path)
    manifest = bindings.settings(tmp_path / "work", tmp_path / "published", args)
    assert args.backend == manifest["backend"] == "purego"
    assert manifest["profile"] == SMOKE
    assert manifest["reproduction_contract"] == designs.reproduction_contract(SMOKE)


def test_preplanned_manuscript_work_is_still_a_fresh_launch_on_windows(tmp_path, monkeypatch):
    from experiments.paper_theory import run as runner

    work, published, control = tmp_path / "work", tmp_path / "published", tmp_path / "control"
    study.plan(work / "evidence" / SMOKE, SMOKE)
    args = _settings_args(tmp_path)
    args.__dict__.update(
        model_root=tmp_path / "code",
        work_dir=work,
        publish_dir=published,
        control_dir=control,
        concurrency=1,
        spool_mib=64,
    )
    calls = []

    def launch_only(options, actual_work, actual_publish):
        calls.append((options.profile, actual_work, actual_publish))
        return 47

    monkeypatch.setattr(runner, "run", launch_only)
    assert runner.launch(args) == 47
    assert calls == [(SMOKE, work.resolve(), published.resolve())]


def test_embedded_venv_dependencies_precede_source_data_exclusions(tmp_path):
    source = tmp_path / "model"
    dependency = source / ".venv" / "Lib" / "site-packages"
    policy = FreshReadPolicy(tmp_path / "work", tmp_path / "published", [source], [dependency])
    for name in ("numpy/core/multiarray.pyd", "matplotlib/mpl-data/fontlist.json", "package/reference.csv"):
        assert policy.classify(dependency / name) == "runtime_dependency"
    for name in ("artifacts/old.csv", "datasets/old.npz", "outputs/cached.json", "inputs/old.sqlite"):
        assert policy.classify(source / name) is None
    assert policy.classify(source / "module.py") == "source"
    assert policy.classify(tmp_path / "work" / "new.csv") == "generated"


def test_windows_font_dependencies_do_not_allow_unrelated_research_data(tmp_path, monkeypatch):
    home, windows = tmp_path / "home", tmp_path / "Windows"
    local = home / "AppData" / "Local"
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("WINDIR", str(windows))
    monkeypatch.setenv("SystemRoot", str(windows))
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    policy = FreshReadPolicy(tmp_path / "work", tmp_path / "published", [tmp_path / "model"])
    for directory in (windows / "Fonts", local / "Microsoft" / "Windows" / "Fonts"):
        directory.mkdir(parents=True)
        assert policy.classify(directory, directory=True) == "font_dependency"
        assert policy.classify(directory / "test.ttf") == "font_dependency"
        assert policy.classify(directory / "measurements.csv") is None
    assert policy.classify(tmp_path / "research-data" / "old.csv") is None


def test_launch_stage_is_created_inside_local_control_without_native_work(tmp_path, monkeypatch):
    import common.runtime.environment as environment
    import common.runtime.storage as storage
    from experiments.paper_theory import run as runner

    work, published, control = tmp_path / "work", tmp_path / "published", tmp_path / "control"
    work.mkdir()
    control.mkdir()
    args = _settings_args(tmp_path)
    args.__dict__.update(
        model_root=Path(__file__).resolve().parents[2],
        control_dir=control,
        concurrency=1,
        spool_mib=64,
        phase=("plot",),
        force=False,
        binding_batch=False,
    )
    environment_values = {
        "TMPDIR": str(control / "tmp"),
        "GOTMPDIR": str(control / "tmp"),
        "PYTHONPYCACHEPREFIX": str(control / "bytecode"),
        "EHK_TEST_INHERITED_EMPTY_VALUE": "",
    }
    for name in (*environment_values, "PYTHON_DOTENV_DISABLED", "GOMODCACHE", "CGO_ENABLED"):
        monkeypatch.setenv(name, os.environ.get(name, ""))
    monkeypatch.setattr(sys, "pycache_prefix", sys.pycache_prefix)
    empty_writes = []
    original_putenv = os.putenv

    def track_putenv(key, value):
        if os.fsdecode(key) == "EHK_TEST_INHERITED_EMPTY_VALUE":
            empty_writes.append(value)
        return original_putenv(key, value)

    monkeypatch.setattr(os, "putenv", track_putenv)
    monkeypatch.setattr(environment, "runtime_environment", lambda *args, **kwargs: dict(environment_values))
    monkeypatch.setattr(bindings, "source_manifest", lambda root: {"model.go": "a" * 64})
    monkeypatch.setattr(bindings, "engine_manifest", lambda root: {"main.go": "b" * 64})

    class NoHookPolicy:
        def __init__(self, *args, **kwargs):
            pass

        def install(self):
            pass  # Never install an irreversible process audit hook in pytest.

        def close(self):
            pass

        def report(self):
            return {"denied_reads": [], "scope": "mock platform lifecycle only"}

    class LocalStorage:
        def __init__(self, *args, **kwargs):
            pass

        def read(self, callback):
            return callback()

        def recover(self):
            pass

        def check(self):
            pass

        def event(self, *args, **kwargs):
            pass

    plotted = []

    class LifecycleOnlyStudy:
        def __init__(self, options, root, build, meso, micro):
            self.options, self.directory = options, Path(root) / "evidence" / options.profile

        def plan(self):
            return study.plan(self.directory, self.options.profile)

        def workflow(self, path):
            return Workflow({"run": self.run, "analyze": self.analyze, "plot": self.plot}, path)

        def build(self):
            raise AssertionError("platform-only check invoked native build")

        def run(self):
            raise AssertionError("platform-only check invoked scientific execution")

        def analyze(self):
            raise AssertionError("platform-only check invoked scientific measurement")

        def plot(self):
            plotted.append(self.options.profile)

    monkeypatch.setattr(runner, "FreshReadPolicy", NoHookPolicy)
    monkeypatch.setattr(storage, "RunStorage", LocalStorage)
    monkeypatch.setattr(study, "TheoryStudy", LifecycleOnlyStudy)
    original_mkdtemp = runner.tempfile.mkdtemp
    created = []

    def local_temporary(*args, **kwargs):
        if kwargs.get("prefix", "").startswith(("ehk-main-link-", "attempt-")):
            assert Path(kwargs["dir"]).resolve() == control.resolve()
            path = original_mkdtemp(*args, **kwargs)
            assert Path(path).resolve().is_relative_to(control.resolve())
            created.append(Path(path))
            return path
        return original_mkdtemp(*args, **kwargs)

    monkeypatch.setattr(runner.tempfile, "mkdtemp", local_temporary)
    assert runner.run(args, work, published) == 0
    assert empty_writes == [], "Unchanged inherited empty values must not be assigned again on Windows"
    assert plotted == [SMOKE]
    assert len(created) == 2
    assert all(path.is_relative_to(control) for path in created)
    assert not next(path for path in created if path.name.startswith("ehk-main-link-")).exists()
