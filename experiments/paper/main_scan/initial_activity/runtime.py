"""Build the first-step collector against an explicitly supplied SMP checkout."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from common.io.json import fingerprint, sha
from common.io.references import portable_path, source_hashes
from common.runtime.environment import runtime_environment
from common.runtime.git import git_fingerprint
from common.runtime.go import source_manifest
from common.runtime.native import build_executable
from common.settings import REPOSITORY_ROOT

NATIVE = Path(__file__).with_name("native")


def build_collector(destination: Path, micro_source: Path, *, base: Path):
    "Keep generated modules/caches in a temporary directory; never edit SMP."
    destination = destination.resolve()
    micro_source = micro_source.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    native_files = [p for p in sorted(NATIVE.iterdir()) if p.suffix in (".go", ".mod", ".sum")]
    inputs = dict(
        micro_sources=source_manifest(micro_source),
        adapter_sources=source_hashes(native_files, root=REPOSITORY_ROOT),
        go_version=subprocess.check_output(["go", "version"], text=True).strip(),
    )
    module = destination / "go.mod"
    module.write_text((NATIVE / "go.mod").read_text() + "\nreplace smp => " + json.dumps(str(micro_source)) + "\n")
    (destination / "go.sum").write_bytes((NATIVE / "go.sum").read_bytes())
    environment = runtime_environment()
    subprocess.run(["go", "mod", "tidy", "-modfile", str(module)], cwd=NATIVE, env=environment, check=True)
    binary = destination / "collector"
    with build_executable(binary, environment) as (target, env):
        subprocess.run(
            ["go", "build", "-modfile", str(module), "-o", str(target), "."], cwd=NATIVE, env=env, check=True
        )
    if (
        source_manifest(micro_source) != inputs["micro_sources"]
        or source_hashes(native_files, root=REPOSITORY_ROOT) != inputs["adapter_sources"]
    ):
        raise RuntimeError("collector source changed during build")
    return binary, dict(
        **inputs,
        source_fingerprint=fingerprint(inputs),
        binary_sha256=sha(binary),
        micro_source=portable_path(micro_source, base=base),
        micro_git=git_fingerprint(micro_source),
    )
