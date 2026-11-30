"""Reusable native probe builds, process-owned transports and option queries.

The module runtime serves serialized interactive measurements. Batch collectors
continue owning one client per task, so independent workers run concurrently.
"""
from __future__ import annotations

import atexit
from collections import OrderedDict
from contextlib import suppress
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import threading
from typing import Any

from smp_bindings.probe import ProbeClient

from common.io.json import fingerprint
from ehk.micro.bridge_collection import probe_binding, probe_inputs


def probe_defaults(client, epsilon=.45):
    """Ask Go for complete versioned defaults, using a minimal valid state."""
    if isinstance(epsilon, bool) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('epsilon must be finite and positive')
    state = dict(step=0, opinions=[0.], graph=dict(directed=True, nodes={0: {}}, adjacency={0: {}}, graph={}),
                 posts={0: [dict(AgentID=0, Step=-1, Opinion=0.)]})
    return client.run(dict(version=1, epsilon=epsilon, measurements=['groups', 'bridges'], states=[state]))['analysis']


@dataclass
class _ClientSlot:
    client: ProbeClient
    lock: Any = field(default_factory=threading.RLock)


class ProbeRuntime:
    """Pin a source build until clear(); isolate transports by PID and binary.

    Call clear only when no work is running. Source edits need an explicit
    refresh; replacing an explicit executable selects a fresh client/defaults.
    """

    def __init__(self, *, cache=None, source=None):
        model = Path(__file__).resolve().parents[3]
        self.cache = Path(cache) if cache is not None else model / 'outputs/runtime/probe'
        self.source = Path(source) if source is not None else model.parent / 'social-media-models'
        self._reset()

    def _reset(self):
        # Never close a parent's inherited transport or acquire inherited locks.
        self._pid = os.getpid()
        self._registry_lock = threading.RLock()
        self._binary_lock = threading.RLock()
        self._defaults_lock = threading.RLock()
        self._clients = {}
        self._binaries = {}
        self._defaults = OrderedDict()

    def _check_pid(self):
        if self._pid != os.getpid():
            self._reset()

    def binary(self):
        self._check_pid()
        override = os.environ.get('SMP_PROBE_BINARY')
        if override:
            path = Path(override).resolve()
            if not path.is_file():
                raise FileNotFoundError(f'SMP_PROBE_BINARY is not a file: {path}')
            return str(path)
        source = Path(os.environ.get('SMP_SOURCE_DIR', self.source)).resolve()
        cache = Path(os.environ.get('SMP_PROBE_CACHE', self.cache)).resolve()
        with self._binary_lock:
            key = str(source), str(cache)
            path = self._binaries.get(key)
            if path is None or not Path(path).is_file():
                inputs = probe_inputs(source)
                binding = probe_binding(cache / fingerprint(inputs), source)
                path = self._binaries[key] = binding['binary']
            return path

    @staticmethod
    def _identity(binary):
        stat = Path(binary).stat()
        return os.getpid(), str(binary), stat.st_size, stat.st_mtime_ns

    def execute(self, operation):
        """Run one SDK operation; evict a failed transport before reuse."""
        return self._execute(self.binary(), operation)

    def _execute(self, binary, operation):
        while True:
            key = self._identity(binary)
            with self._registry_lock:
                slot = self._clients.get(key)
                if slot is None:
                    slot = self._clients[key] = _ClientSlot(ProbeClient(binary))
            with slot.lock:
                with self._registry_lock:
                    if self._clients.get(key) is not slot:
                        continue
                try:
                    return operation(slot.client)
                except BaseException:
                    with self._registry_lock:
                        if self._clients.get(key) is slot:
                            self._clients.pop(key)
                    with suppress(Exception):
                        slot.client.close()
                    raise

    def request(self, request):
        return self.execute(lambda client: client.run(request))

    def defaults(self, epsilon):
        if isinstance(epsilon, bool) or not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError('epsilon must be finite and positive')
        binary = self.binary()
        key = self._identity(binary), epsilon
        with self._defaults_lock:
            value = self._defaults.get(key)
            if value is None:
                value = self._execute(binary, lambda client: probe_defaults(client, epsilon))
                self._defaults[key] = value
                while len(self._defaults) > 8:
                    self._defaults.popitem(last=False)
            self._defaults.move_to_end(key)
            return json.loads(json.dumps(value, allow_nan=False))

    def close(self):
        self._check_pid()
        with self._registry_lock:
            slots = list(self._clients.values())
            self._clients.clear()
        for slot in slots:
            with slot.lock, suppress(Exception):
                slot.client.close()

    def clear(self):
        self.close()
        with self._binary_lock:
            self._binaries.clear()
        with self._defaults_lock:
            self._defaults.clear()


runtime = ProbeRuntime()
atexit.register(runtime.close)
