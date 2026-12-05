"""Authenticated native adapters and gzip histories for the three selected sources."""
from __future__ import annotations

import gzip
import json
import os
import subprocess
import time
from pathlib import Path

from common.experiments.plans import freeze_manifest
from common.io.atomic import atomic_path
from common.io.json import fingerprint, read_json, sha
from common.io.references import portable_path, resolve_path
from common.runtime.environment import runtime_environment
from common.runtime.go import source_manifest
from common.runtime.native import build_executable, executable_path


def _compile(command, *, cwd, env, log):
    """Keep native diagnostics available even when compilation fails."""
    with log.open('ab') as stream:
        stream.write(('\n$ '+subprocess.list2cmdline(command)+'\n').encode('utf-8'))
        stream.flush()
        result = subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'native audit build failed with {result.returncode}; inspect {log}')


def build_identity(inputs):
    """Native content, patches, compiler and flags identify a build, not its mount."""
    return {key: value for key, value in inputs.items() if key != "source"}


def build(source, destination, *, march=False):
    source, destination = resolve_path(source, base=Path.cwd()), Path(destination).resolve()
    if march and not any((source/'cmd/repro-audit').glob('*.go')):
        raise ValueError(
            f'March source {source} lacks cmd/repro-audit; select the '
            'repro/202603-58f8a49-deterministic branch in that worktree')
    destination.mkdir(parents=True, exist_ok=True)
    native = Path(__file__).parent / 'native'
    inputs = dict(source=portable_path(source, base=destination), source_files=source_manifest(source),
        git_head=subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip(),
        tracked_patch_sha256=fingerprint(subprocess.check_output(['git', '-C', str(source), 'diff', 'HEAD'], text=True)),
        adapter={} if march else {p.name: sha(p) for p in (native/'modern').glob('*.go') if not p.name.endswith('_test.go')},
        adapter_module_sha256=None if march else sha(native/'go.mod'),
        go_version=subprocess.check_output(['go', 'version'], text=True).strip(),
        flags=['-trimpath'], mode='march-repro-command' if march else 'linked-modern-adapter')
    target = destination / ('audit.exe' if os.name == 'nt' else 'audit')
    manifest = destination / 'build.json'
    if manifest.exists():
        saved = read_json(manifest)
        if build_identity(saved['inputs']) != build_identity(inputs) or not target.is_file() or sha(target) != saved['binary_sha256']:
            raise ValueError('Native source or executable changed; use a new study directory')
        return dict(saved, binary=str(target))
    env = runtime_environment()
    log = destination/'build.log'
    started = time.perf_counter()
    with build_executable(target, env) as (compiled, environment):
        if march:
            _compile(['go', 'build', '-trimpath', '-o', str(compiled), './cmd/repro-audit'],
                     cwd=source, env=environment, log=log)
        else:
            modfile = destination/'go.mod'
            modfile.write_text((native/'go.mod').read_text()+'\nreplace smp => '+json.dumps(str(source))+'\n')
            _compile(['go', 'mod', 'tidy', '-modfile', str(modfile)], cwd=native, env=environment, log=log)
            _compile(['go', 'build', '-trimpath', '-modfile', str(modfile), '-o', str(compiled), './modern'],
                     cwd=native, env=environment, log=log)
    seconds = time.perf_counter()-started
    if source_manifest(source) != inputs['source_files'] or (not march and inputs['adapter'] != {
            p.name:sha(p) for p in (native/'modern').glob('*.go') if not p.name.endswith('_test.go')}):
        raise ValueError('Native sources changed during compilation')
    result = dict(inputs=inputs, binary=portable_path(target, base=destination), binary_sha256=sha(target), build_seconds=seconds,
        build_info=subprocess.check_output(['go', 'version', '-m', str(target)], text=True))
    freeze_manifest(manifest, result)
    return dict(result, binary=str(target))


def execute(binary, request, output):
    """Capture every physical update. Timing is original execution, never cache lookup."""
    output = Path(output)
    env = runtime_environment()
    env.update(GOMAXPROCS='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    binary = executable_path(binary)
    started = time.perf_counter()
    with atomic_path(output) as temporary:
        with temporary.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as compressed:
            with (output.parent/'stderr.log').open('wb') as errors:
                process = subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                           stderr=errors, env=env)
                try:
                    process.stdin.write(json.dumps(request, allow_nan=False).encode())
                    process.stdin.close()
                    for block in iter(lambda: process.stdout.read(1 << 20), b''):
                        compressed.write(block)
                    code = process.wait()
                    if code:
                        raise RuntimeError(f'native audit failed with {code}; inspect {output.parent / "stderr.log"}')
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
                    process.stdout.close()
    return time.perf_counter()-started


def endpoint_pathway(binary, nodes, edges, opinions, epsilon):
    request = dict(fixture=dict(nodes=nodes, edges=edges, opinions=opinions), epsilon=epsilon)
    result = subprocess.run([str(executable_path(binary)), 'measure'], input=json.dumps(request),
                            text=True, check=True, capture_output=True, env=runtime_environment())
    return json.loads(result.stdout)
