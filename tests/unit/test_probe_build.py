"""Build publication and immutable receipt validation shared by both repos."""
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest

from ehk.micro import bridge_collection as collection


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / 'source'
    root.mkdir()
    (root / 'go.mod').write_text('module example\n')
    (root / 'go.sum').write_text('')
    (root / 'main.go').write_text('package main\n')
    monkeypatch.delenv('SMP_PROBE_BINARY', raising=False)
    with patch.object(collection.subprocess, 'check_output', return_value='go version test'):
        yield root


def build(command, **kwargs):
    Path(command[command.index('-o') + 1]).write_bytes(b'complete executable')


def test_receipt_reuses_binary_and_rejects_changed_sources(tmp_path, source):
    output = tmp_path / 'binding'
    with patch.object(collection.subprocess, 'run', side_effect=build) as compiler:
        first = collection.probe_binding(output, source)
        assert collection.probe_binding(output, source) == first
        assert compiler.call_count == 1
        saved = json.loads((output / 'probe.json').read_text())
        assert saved['inputs']['build_flags'] == ['-trimpath', '-buildvcs=false']
        (source / 'main.go').write_text('package different\n')
        with pytest.raises(ValueError, match='changed'):
            collection.probe_binding(output, source)
        assert json.loads((output / 'probe.json').read_text()) == saved
        assert Path(first['binary']).read_bytes() == b'complete executable'


def test_failed_build_does_not_publish_partial_executable(tmp_path, source):
    output = tmp_path / 'binding'

    def fail(command, **kwargs):
        build(command)
        raise subprocess.CalledProcessError(1, command)

    with patch.object(collection.subprocess, 'run', side_effect=fail), pytest.raises(subprocess.CalledProcessError):
        collection.probe_binding(output, source)
    assert not (output / 'probe.json').exists()
    assert not (output / 'smp-probe.exe').exists()
    assert not (output / 'smp-probe').exists()
    assert not list(output.glob('*.tmp'))


def test_external_binary_is_authenticated_without_build(tmp_path, source):
    output = tmp_path / 'binding'
    binary = tmp_path / 'provided.exe'
    binary.write_bytes(b'explicit executable')
    with patch.object(collection.subprocess, 'run') as compiler:
        binding = collection.probe_binding(output, source, binary)
        compiler.assert_not_called()
        assert binding['inputs']['binary_origin'] == 'external_source_unverified'
        binary.write_bytes(b'replacement')
        with pytest.raises(ValueError, match='changed'):
            collection.probe_binding(output, source, binary)
