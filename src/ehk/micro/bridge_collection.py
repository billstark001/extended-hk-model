"""Public probe collection adapter; Go owns all group and bridge decisions."""
from __future__ import annotations

import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping, cast

from common.experiments.plans import freeze_manifest
from common.io.atomic import atomic_path
from common.io.json import fingerprint, sha
from common.io.references import portable_path, resolve_path
from common.runtime.environment import runtime_environment
from common.runtime.go import source_manifest
from common.runtime.locks import file_lock
from common.runtime.native import build_executable


def probe_inputs(micro_root: Path, *, external=False) -> dict[str, Any]:
    """Return the existing source/SDK/toolchain identity used by probe receipts."""
    import smp_bindings

    sources = source_manifest(micro_root)
    bindings_root = Path(smp_bindings.__file__).resolve().parent
    bindings = {p.relative_to(bindings_root).as_posix(): sha(p)
                for p in sorted(bindings_root.rglob('*.py'))
                if not any(part.startswith('._') or part in ('__pycache__', '__MACOSX', '.DS_Store')
                           for part in p.relative_to(bindings_root).parts)}
    return dict(source=fingerprint(sources), sources=sources, bindings=fingerprint(bindings),
                    binding_files=bindings, go_version=subprocess.check_output(['go', 'version'], text=True).strip(),
                    build_flags=['-trimpath', '-buildvcs=false'],
                    binary_origin='external_source_unverified' if external else 'local_authenticated_build')


def probe_binding(directory: Path, micro_root: Path, binary: Path | None = None) -> dict[str, Any]:
    """Build or authenticate a probe without modifying the solver checkout.

    Preserve the receipt schema and build flags used by existing collections;
    serialize independent builders and publish complete executables atomically.
    """
    directory, micro_root = directory.resolve(), micro_root.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with file_lock(directory / 'probe.lock', timeout=180.):
        return _locked_probe_binding(directory, micro_root, binary)


def _locked_probe_binding(directory, micro_root, binary):
    configured = binary or (Path(os.environ['SMP_PROBE_BINARY']) if os.environ.get('SMP_PROBE_BINARY') else None)
    target = configured.resolve() if configured else directory / ('smp-probe.exe' if os.name == 'nt' else 'smp-probe')
    identity = probe_inputs(micro_root, external=configured is not None)
    manifest_path = directory / 'probe.json'
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding='utf-8'))
        if (saved['inputs'] != identity or resolve_path(saved['binary'], base=directory) != target
                or sha(target) != saved['sha256']):
            raise ValueError('Probe source, binding or binary changed; use a new study directory')
        return cast(dict[str, Any], {**saved, 'binary': str(target)})
    if configured is None:
        # Go's content-validated build cache is reusable across studies. Only
        # temporary build files are study-owned; a cold private cache per study
        # needlessly recompiles the entire SQLite dependency tree.
        environment = runtime_environment()
        temporary = directory / 'tmp'
        temporary.mkdir(exist_ok=True)
        environment.update(GOTMPDIR=str(temporary), TMPDIR=str(temporary))
        with atomic_path(target) as staged:
            with build_executable(staged, environment) as (compiled, build_environment):
                subprocess.run(['go', 'build', *identity['build_flags'], '-o', str(compiled), './cmd/smp-probe'],
                               cwd=micro_root, env=build_environment, check=True, capture_output=True)
            if source_manifest(micro_root) != identity['sources']:
                raise ValueError('Probe source changed during build')
    if source_manifest(micro_root) != identity['sources']:
        raise ValueError('Probe source changed during build')
    result = dict(binary=portable_path(target, base=directory), sha256=sha(target), inputs=identity)
    freeze_manifest(manifest_path, result)
    return {**result, 'binary': str(target)}


def native_options(binary: str, *, stop_at_contact: bool = False) -> dict[str, Any]:
    """Resolve complete versioned options in Go, then freeze explicit overrides."""
    from smp_bindings.probe import ProbeClient

    from ehk.micro.probe import probe_defaults

    with ProbeClient(binary) as client:
        options = probe_defaults(client)
    bridges = dict(options['bridge_options'], branch_sides=True, stop_at_contact=stop_at_contact)
    return dict(groups=options['group_options'], bridges=bridges)


@contextmanager
def collection_client(binary: str):
    """One process-owned transport for a task's discovery and final requests."""
    from smp_bindings.probe import ProbeClient

    with ProbeClient(binary) as client:
        yield client


def assert_collection_idle(directory: Path) -> None:
    """Refuse retiring a directory while an orphan native writer owns its lock.

    This probes an existing lock only: no byte is written and no lock file is
    created or removed. The enclosing study session prevents another workflow
    from starting a new writer between this probe and retirement.
    """
    lock = Path(directory) / '.collection.lock'
    if lock.is_symlink():
        raise ValueError('Native collection lock cannot be an alias')
    if not lock.exists():
        return
    with file_lock(lock, create=False, busy_message='Native collection is still active: ' + str(directory)):
        pass


def collect_saved_run(source: Path, output: Path, metadata: Mapping[str, Any], *, binary: str,
                      options: Mapping[str, Any], collection: Mapping[str, Any],
                      identity: Mapping[str, Any], end: int | None = None,
                      client=None) -> dict[str, Any]:
    """Observe an existing record densely and write selected SQLite products."""
    from smp_bindings.probe import OutputSpec, analyze_run

    if client is None:
        with collection_client(binary) as owned_client:
            return collect_saved_run(source, output, metadata, binary=binary, options=options,
                                     collection=collection, identity=identity, end=end, client=owned_client)
    return cast(dict[str, Any], analyze_run(source, epsilon=.45, metadata=metadata, groups=options['groups'],
                           bridges=options['bridges'], end=end, output_stride=50,
                           source_compatibility='legacy_header_actor', client=client,
                           collection=collection, output=OutputSpec(directory=output, metadata=identity)))
