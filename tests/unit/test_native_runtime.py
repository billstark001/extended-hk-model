"""Local Darwin linking and execution preserve frozen external bindings."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import pytest

from common.io.json import sha
from common.runtime import native
from experiments.paper.validation.simulator_audit import runtime as audit


@pytest.fixture
def darwin(tmp_path, monkeypatch):
    original = tempfile.TemporaryDirectory

    def local_temporary(*, prefix, dir):
        assert dir == '/private/tmp'
        return original(prefix=prefix, dir=tmp_path)

    monkeypatch.setattr(native.sys, 'platform', 'darwin')
    monkeypatch.setattr(native.tempfile, 'TemporaryDirectory', local_temporary)


def test_darwin_build_uses_local_output_and_temporaries(tmp_path, darwin):
    target = tmp_path / 'external' / 'audit'
    environment = {'TMPDIR': 'external-tmp', 'GOTMPDIR': 'external-go-tmp', 'OTHER': 'preserved'}
    with native.build_executable(target, environment) as (compiled, child_environment):
        assert compiled != target
        assert Path(child_environment['TMPDIR']) == compiled.parent / 'tmp'
        assert child_environment['TMPDIR'] == child_environment['GOTMPDIR']
        assert Path(child_environment['TMPDIR']).is_dir()
        assert child_environment['OTHER'] == 'preserved'
        compiled.write_bytes(b'complete executable')
        compiled.chmod(0o755)
    assert target.read_bytes() == b'complete executable'
    assert not compiled.exists()
    assert environment['TMPDIR'] == 'external-tmp'
    if os.name != 'nt':
        assert target.stat().st_mode & 0o111


def test_failed_darwin_build_retains_original_binary(tmp_path, darwin):
    target = tmp_path / 'audit'
    target.write_bytes(b'original executable')
    with pytest.raises(subprocess.CalledProcessError):
        with native.build_executable(target, {}) as (compiled, _):
            compiled.write_bytes(b'partial executable')
            raise subprocess.CalledProcessError(1, 'compiler')
    assert target.read_bytes() == b'original executable'
    assert not compiled.exists()


def test_execution_cache_authenticates_original_and_repairs_local_copy(tmp_path, darwin):
    binary = tmp_path / 'external' / 'audit'
    binary.parent.mkdir()
    binary.write_bytes(b'first executable')
    binary.chmod(0o755)
    cache = tmp_path / 'local-cache'
    first = native.executable_path(binary, cache_root=cache)
    assert first == cache / sha(binary) / 'audit'
    assert first.read_bytes() == binary.read_bytes()
    first.write_bytes(b'corrupt copy')
    assert native.executable_path(binary, cache_root=cache) == first
    assert first.read_bytes() == binary.read_bytes()
    binary.write_bytes(b'second executable')
    second = native.executable_path(binary, cache_root=cache)
    assert second != first
    assert first.read_bytes() == b'first executable'
    assert second.read_bytes() == b'second executable'


def test_other_platforms_keep_output_environment_and_execution_path(tmp_path, monkeypatch):
    monkeypatch.setattr(native.sys, 'platform', 'linux')
    target = tmp_path / 'audit'
    environment = {'TMPDIR': 'original'}
    with native.build_executable(target, environment) as (compiled, child_environment):
        assert compiled == target
        assert child_environment is environment
    assert native.executable_path(target) == target
    assert not target.exists()


@pytest.mark.parametrize('march', (False, True))
def test_audit_build_keeps_original_receipt_and_reuses_it(tmp_path, darwin, monkeypatch, march):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'go.mod').write_text('module smp\n')
    (source / 'go.sum').write_text('')
    (source / 'main.go').write_text('package main\n')
    if march:
        command_source = source / 'cmd/repro-audit'
        command_source.mkdir(parents=True)
        (command_source / 'main.go').write_text('package main\n')
    output = tmp_path / 'external' / 'runtime'
    commands = []

    def compile(command, **options):
        commands.append(command)
        assert Path(options['env']['TMPDIR']).is_dir()
        assert options['env']['TMPDIR'] == options['env']['GOTMPDIR']
        if command[1] == 'build':
            target = Path(command[command.index('-o') + 1])
            assert not target.is_relative_to(output)
            target.write_bytes(b'authenticated executable')
            target.chmod(0o755)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(audit.subprocess, 'run', compile)
    monkeypatch.setattr(audit.subprocess, 'check_output', lambda *args, **kwargs: 'test-version')
    binding = audit.build(source, output, march=march)
    binary = output / ('audit.exe' if os.name == 'nt' else 'audit')
    assert binding['binary'] == str(binary)
    assert binding['binary_sha256'] == sha(binary)
    receipt = (output / 'build.json').read_bytes()
    count = len(commands)
    assert audit.build(source, output, march=march) == binding
    assert len(commands) == count
    assert (output / 'build.json').read_bytes() == receipt


def test_audit_compiler_failure_retains_diagnostics(tmp_path):
    log = tmp_path / 'build.log'
    command = [sys.executable, '-c',
               'import sys; print("compiler stdout"); print("compiler stderr", file=sys.stderr); sys.exit(2)']
    with pytest.raises(RuntimeError, match='failed with 2; inspect'):
        audit._compile(command, cwd=tmp_path, env=os.environ.copy(), log=log)
    diagnostics = log.read_text()
    assert 'compiler stdout' in diagnostics
    assert 'compiler stderr' in diagnostics
    assert str(sys.executable) in diagnostics


def test_missing_march_command_rejected_before_build(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    output = tmp_path / 'runtime'
    with pytest.raises(ValueError, match='lacks cmd/repro-audit'):
        audit.build(source, output, march=True)
    assert not output.exists()
