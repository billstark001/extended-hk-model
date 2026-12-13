"""Scientific read auditing ends before verified temporary-directory cleanup."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from common.experiments.lifecycle import Workflow
from common.io.json import atomic_json
from experiments.paper_theory import run as runner
from experiments.paper_theory.evidence.fresh_reads import FreshReadPolicy


def test_audit_lifetime_preserves_active_read_restrictions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stage = tmp_path / "control" / "ehk-main-link-fixture"
    (stage / "tmp").mkdir(parents=True)
    policy = FreshReadPolicy(tmp_path / "work", tmp_path / "publish", [], generated=(stage,))
    policy.audit("open", (str(stage / "tmp"), None, os.O_RDONLY))
    # The hook cannot recover os.open's dir_fd, so active relative reads stay denied.
    with pytest.raises(PermissionError):
        policy.audit("open", ("tmp", None, os.O_RDONLY))
    with pytest.raises(PermissionError):
        policy.audit("open", (str(tmp_path / "outside.csv"), "r", 0))
    denied = list(policy.denied)
    policy.close()
    policy.audit("open", ("tmp", None, os.O_RDONLY))
    assert policy.denied == denied
    assert policy.classify(tmp_path / "outside.csv") is None


def test_real_audit_hook_allows_nested_cleanup_only_after_scope_closes(tmp_path):
    # A subprocess contains Python's irreversible hook. POSIX exercises rmtree's
    # real dir_fd descent; Windows also verifies the same relative audit event.
    source = Path(__file__).resolve().parents[2]
    script = r'''
import json, os, shutil, sys
from pathlib import Path
from experiments.paper_theory.evidence.fresh_reads import FreshReadPolicy
root = Path(sys.argv[1])
stage = root / 'control' / 'ehk-main-link-fixture'
(stage / 'tmp' / 'nested').mkdir(parents=True)
(stage / 'tmp' / 'nested' / 'generated.txt').write_text('generated')
outside = root / 'old.csv'
outside.write_text('old data')
relative_opens = []
def observe(event, args):
    if event == 'open' and isinstance(args[0], str) and not os.path.isabs(args[0]):
        relative_opens.append(args[0])
sys.addaudithook(observe)
policy = FreshReadPolicy(root / 'work', root / 'publish', [], generated=(stage,))
policy.install()
try:
    outside.read_text()
except PermissionError:
    pass
else:
    raise AssertionError('active policy allowed external scientific data')
try:
    policy.audit('open', ('tmp', None, os.O_RDONLY))
except PermissionError:
    pass
else:
    raise AssertionError('active policy unexpectedly accepts unresolvable relative read')
policy.close()
shutil.rmtree(stage)
assert not stage.exists()
if os.name == 'posix' and shutil.rmtree.avoids_symlink_attacks:
    assert 'tmp' in relative_opens, relative_opens
print(json.dumps({'denied_reads': policy.report()['denied_reads'], 'cleanup': 'complete'}))
'''
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path)], cwd=source,
                            capture_output=True, text=True, check=True)
    report = json.loads(result.stdout)
    assert report["cleanup"] == "complete"
    assert report["denied_reads"] == [str(tmp_path / "old.csv"), "tmp"]


def test_cleanup_rejects_targets_outside_the_created_control_directory(tmp_path):
    control = tmp_path / "control"
    outside = tmp_path / "outside" / "ehk-main-link-fixture"
    outside.mkdir(parents=True)
    marker = outside / "keep.txt"
    marker.write_text("keep")
    with pytest.raises(ValueError, match="cleanup target differs"):
        runner._cleanup_stage(outside.resolve(), control)
    assert marker.read_text() == "keep"


def test_cleanup_rejects_a_replaced_stage_symlink(tmp_path):
    control, outside = tmp_path / "control", tmp_path / "outside"
    control.mkdir()
    outside.mkdir()
    stage = control / "ehk-main-link-fixture"
    try:
        stage.symlink_to(outside, target_is_directory=True)
    except OSError as error:
        if getattr(error, "winerror", None) == 1314:
            pytest.skip("Windows account cannot create directory symbolic links")
        raise
    with pytest.raises(ValueError, match="cleanup target differs"):
        runner._cleanup_stage(stage, control)
    assert outside.is_dir()


@pytest.mark.parametrize("primary_failure", [False, True])
@pytest.mark.parametrize("cleanup_failure", [False, True])
def test_run_reports_cleanup_separately_and_preserves_scientific_outcome(
    tmp_path, monkeypatch, primary_failure, cleanup_failure
):
    import common.runtime.environment as environment
    import common.runtime.storage as storage
    from experiments.paper_theory import study
    from experiments.paper_theory.evidence import bindings

    work, publish, control = (tmp_path / name for name in ("work", "publish", "control"))
    work.mkdir()
    control.mkdir()
    for name in ("PYTHON_DOTENV_DISABLED", "GOMODCACHE", "CGO_ENABLED", "TMPDIR", "GOTMPDIR",
                 "PYTHONPYCACHEPREFIX"):
        monkeypatch.setenv(name, os.environ.get(name, ""))
    monkeypatch.setattr(sys, "pycache_prefix", sys.pycache_prefix)
    monkeypatch.setattr(environment, "runtime_environment", lambda *args: {
        "TMPDIR": str(control), "GOTMPDIR": str(control), "PYTHONPYCACHEPREFIX": str(control / "bytecode"),
    })
    policies = []

    class ObservedPolicy(FreshReadPolicy):
        def install(self):
            policies.append(self)  # Keep irreversible hooks out of the pytest process.

        def report(self):
            assert self.active, "the scientific report must be finalized within its audit scope"
            return super().report()

    class FixtureStudy:
        def __init__(self, options, root, *args):
            self.directory = Path(root) / "evidence" / options.profile

        def plan(self):
            plan = {"tasks": [{"id": "fixture", "kind": "measure"}]}
            atomic_json(self.directory / "plan.json", plan)
            return plan

        def workflow(self, path):
            def plot():
                if primary_failure:
                    raise RuntimeError("original scientific failure")
            return Workflow({"run": lambda: None, "analyze": lambda: None, "plot": plot}, path)

        def run(self):
            pytest.fail("test must not run a solver")

        def analyze(self):
            pytest.fail("test must not analyze scientific data")

    class FixtureStorage:
        def __init__(self, *args, **kwargs):
            pass

        def recover(self):
            pass

        def check(self):
            pass

        def read(self, callback):
            return callback()

    monkeypatch.setattr(runner, "FreshReadPolicy", ObservedPolicy)
    monkeypatch.setattr(bindings, "settings", lambda *args: {})
    monkeypatch.setattr(study, "TheoryStudy", FixtureStudy)
    monkeypatch.setattr(storage, "RunStorage", FixtureStorage)
    original_rmtree = runner.shutil.rmtree

    def remove_generated(stage):
        assert policies and not policies[0].active
        policies[0].audit("open", ("tmp", None, os.O_RDONLY))
        if cleanup_failure:
            raise PermissionError("temporary directory is busy")
        original_rmtree(stage)

    monkeypatch.setattr(runner.shutil, "rmtree", remove_generated)
    args = SimpleNamespace(
        resume=False, model_root=tmp_path, meso_root=tmp_path / "meso", micro_root=tmp_path / "micro",
        control_dir=control, backend="purego", profile="main_smoke", horizon=None,
        concurrency=1, spool_mib=64, phase=("plot",),
    )
    if primary_failure:
        with pytest.raises(RuntimeError, match="original scientific failure"):
            runner.run(args, work, publish)
    else:
        assert runner.run(args, work, publish) == 0
    attempt = next(control.glob("attempt-*"))
    status = json.loads((attempt / "status.json").read_text())
    assert status["state"] == ("failed" if primary_failure else "complete")
    if primary_failure:
        assert status["error"] == "original scientific failure"
    expected = "failed" if cleanup_failure else "complete"
    cleanup = json.loads((attempt / "cleanup.json").read_text())
    assert cleanup["state"] == expected
    assert cleanup["scientific_state"] == status["state"]
    assert json.loads((control / "cleanup.json").read_text()) == cleanup
    assert json.loads((publish / "cleanup.json").read_text()) == cleanup
    if cleanup_failure:
        assert cleanup["error"] == "PermissionError: temporary directory is busy"
        original_rmtree(Path(cleanup["stage"]))
    else:
        assert not Path(cleanup["stage"]).exists()
