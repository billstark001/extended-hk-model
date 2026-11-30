"""Probe transport lifetime and cache identity across calls and source edits."""
from unittest.mock import patch

import pytest

from ehk.micro import probe


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    executable = tmp_path / 'probe.exe'
    executable.write_bytes(b'probe')
    monkeypatch.setenv('SMP_PROBE_BINARY', str(executable))
    runtime = probe.ProbeRuntime(cache=tmp_path / 'cache')
    yield runtime
    runtime.clear()


class Client:
    instances = []

    def __init__(self, binary):
        self.closed = False
        self.requests = []
        self.instances.append(self)

    def run(self, request):
        self.requests.append(request)
        if request.get('fail'):
            raise ValueError('native failure')
        return {'analysis': {'group_options': {'epsilon': request['epsilon']}, 'bridge_options': {}}}

    def close(self):
        self.closed = True


def test_defaults_cached_defensively_and_failure_evicts_transport(runtime):
    Client.instances = []
    with patch.object(probe, 'ProbeClient', Client):
        first = runtime.defaults(.45)
        first['group_options']['epsilon'] = 999
        assert runtime.defaults(.45)['group_options']['epsilon'] == .45
        assert len(Client.instances) == len(Client.instances[0].requests) == 1
        with pytest.raises(ValueError, match='native failure'):
            runtime.request({'fail': True})
        assert Client.instances[0].closed
        runtime.request({'epsilon': .4})
        assert len(Client.instances) == 2
        runtime.clear()
        assert Client.instances[-1].closed
        runtime.defaults(.45)
        assert len(Client.instances) == 3


def test_binary_replacement_invalidates_client_and_defaults(runtime, monkeypatch, tmp_path):
    Client.instances = []
    with patch.object(probe, 'ProbeClient', Client):
        runtime.defaults(.45)
        replacement = tmp_path / 'other.exe'
        replacement.write_bytes(b'another probe')
        monkeypatch.setenv('SMP_PROBE_BINARY', str(replacement))
        runtime.defaults(.45)
        assert len(Client.instances) == 2


def test_pid_change_discards_inherited_locks_and_transport(runtime):
    Client.instances = []
    with patch.object(probe, 'ProbeClient', Client):
        runtime.defaults(.45)
        runtime._pid -= 1
        runtime.defaults(.45)
        assert len(Client.instances) == 2
        assert not Client.instances[0].closed  # The parent's transport is not ours to close.


@pytest.mark.parametrize('epsilon', [True, 0, -.1, float('nan'), float('inf')])
def test_invalid_defaults_do_not_start_native_client(runtime, epsilon):
    with patch.object(probe, 'ProbeClient') as client, pytest.raises(ValueError):
        runtime.defaults(epsilon)
    client.assert_not_called()
