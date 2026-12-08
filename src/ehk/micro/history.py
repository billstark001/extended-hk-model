"""Authenticated every-update SMP histories and canonical saved-state measurements.

The transport links the actual SMP model and recommendation factories.  Study
selection, task persistence, independent sampling units and figures belong to
callers.  Importing this module does not build, execute or configure a process.
"""

from __future__ import annotations

import gzip
import json
import math
import operator
import os
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import scipy

from common.experiments.plans import freeze_manifest
from common.io.atomic import atomic_path
from common.io.json import fingerprint, read_json, sha
from common.io.references import portable_path
from common.runtime.environment import runtime_environment
from common.runtime.git import git_fingerprint
from common.runtime.go import source_manifest
from common.runtime.locks import file_lock
from common.runtime.native import build_executable, executable_path
from common.runtime.process import cancellation_event, run_isolated, run_jsonl
from ehk.analysis.trajectories import piecewise_linear_integral_trapz
from ehk.metrics.evaluation import MeasurementEvaluator
from ehk.metrics.polarization import opinion_peak_count
from ehk.metrics.protocol import METRIC_PROTOCOL
from ehk.metrics.state import MeasurementRecord
from ehk.metrics.trajectory import pathway_index
from ehk.micro.observables import calc_active_step, get_triads_stats

_NATIVE = Path(__file__).with_name("_history_native")
_POLICIES = ("StructureM9", "OpinionM9")


def _adapter_sources() -> dict[str, str]:
    return {path.name: sha(path) for path in sorted(_NATIVE.glob("*.go")) if not path.name.endswith("_test.go")}


def _compile(command, *, environment, log):
    with log.open("ab") as stream:
        stream.write(("\n$ " + subprocess.list2cmdline(command) + "\n").encode("utf-8"))
        stream.flush()
        result = subprocess.run(command, cwd=_NATIVE, env=environment, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"history runtime build failed ({result.returncode}); inspect {log}")


def build_history_runtime(source, destination) -> dict[str, Any]:
    """Build once against an explicit SMP checkout; reject incompatible reuse.

    Modules, compiler logs and the executable live in ``destination``.  No
    runtime checkout or historical producer manifest is modified.  Concurrent
    preparation uses the common process-released build lock.
    """
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not (source / "go.mod").is_file():
        raise FileNotFoundError(f"SMP module not found: {source}")
    destination.mkdir(parents=True, exist_ok=True)
    with file_lock(destination / "build.lock", timeout=180.0):
        inputs = dict(
            protocol="ehk-history-native-v1",
            source=str(source),
            source_files=source_manifest(source),
            git=git_fingerprint(source),
            adapter=_adapter_sources(),
            adapter_module_sha256=sha(_NATIVE / "go.mod"),
            go_version=subprocess.check_output(["go", "version"], text=True).strip(),
            flags=["-trimpath"],
            mode="linked-smp-history-transport",
        )
        target = destination / ("history.exe" if os.name == "nt" else "history")
        manifest = destination / "build.json"
        if manifest.exists():
            saved = read_json(manifest)
            def scientific(value):
                return {key: item for key, item in value.items() if key not in ("source", "git")}
            if scientific(saved["inputs"]) != scientific(inputs) or not target.is_file() or sha(target) != saved["binary_sha256"]:
                raise ValueError("history source or executable changed; use a new build directory")
            for name, key in (("go.mod", "module_sha256"), ("go.sum", "sum_sha256")):
                if sha(destination / name) != saved[key]:
                    raise ValueError(f"history build module manifest changed: {name}")
            return {**saved, "binary": str(target), "inputs": {**saved["inputs"], "source": str(source)}}
        environment = runtime_environment()
        log, modfile = destination / "build.log", destination / "go.mod"
        modfile.write_text(
            (_NATIVE / "go.mod").read_text(encoding="utf-8") + "\nreplace smp => " + json.dumps(str(source)) + "\n",
            encoding="utf-8",
        )
        started = time.perf_counter()
        with build_executable(target, environment) as (compiled, env):
            _compile(["go", "mod", "tidy", "-modfile", str(modfile)], environment=env, log=log)
            _compile(
                ["go", "build", "-trimpath", "-modfile", str(modfile), "-o", str(compiled), "."],
                environment=env,
                log=log,
            )
        if (
            source_manifest(source) != inputs["source_files"]
            or _adapter_sources() != inputs["adapter"]
            or sha(_NATIVE / "go.mod") != inputs["adapter_module_sha256"]
        ):
            raise ValueError("history sources changed during compilation; use a new build directory")
        result = dict(
            inputs={**inputs, "source": portable_path(source, base=destination)},
            binary=portable_path(target, base=destination),
            binary_sha256=sha(target),
            build_seconds=time.perf_counter() - started,
            build_info=subprocess.check_output(["go", "version", "-m", str(target)], text=True),
            module_sha256=sha(modfile),
            sum_sha256=sha(destination / "go.sum"),
        )
        freeze_manifest(manifest, result)
        return {**result, "binary": str(target), "inputs": inputs}


def _check_cancelled():
    stop = cancellation_event()
    if stop is not None and stop.is_set():
        raise KeyboardInterrupt("history execution cancelled")


def _execute_history(binary, request, output):
    """Opaque callable for common.run_isolated; stream without a dense spool."""
    output = Path(output)
    binary = executable_path(binary)
    environment = runtime_environment()
    started = time.perf_counter()
    _check_cancelled()
    with atomic_path(output) as temporary:
        with (
            temporary.open("wb") as raw,
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed,
            (output.parent / "stderr.log").open("wb") as errors,
        ):
            process = subprocess.Popen(
                [str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, env=environment
            )
            try:
                process.stdin.write(json.dumps(request, allow_nan=False).encode("utf-8"))
                process.stdin.close()
                for block in iter(lambda: process.stdout.read(1 << 20), b""):
                    _check_cancelled()
                    compressed.write(block)
                code = process.wait()
                if code:
                    raise RuntimeError(f"history runtime failed ({code}); inspect {output.parent / 'stderr.log'}")
                _check_cancelled()
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                process.stdout.close()
    return time.perf_counter() - started


def execute_history(binary, request, output, *, isolated=True) -> float:
    """Capture gzip JSONL and return original execution wall seconds.

    Default execution uses the common cancellable process-tree boundary.  A
    caller already isolating the complete simulation/measurement task can pass
    ``isolated=False`` to avoid another spawn.  Both paths pass explicit
    single-thread resource settings to the native child and publish only a
    successful complete gzip stream; neither changes the caller's environment.
    """
    if type(isolated) is not bool:
        raise TypeError("isolated must be boolean")
    binary, output = Path(binary).resolve(), Path(output).resolve()
    if not binary.is_file():
        raise FileNotFoundError(binary)
    _validate_request(request)
    if isolated:
        return run_isolated(_execute_history, str(binary), request, str(output))
    return _execute_history(str(binary), request, str(output))


def _integer(value, *, minimum=0):
    return type(value) is int and value >= minimum


def _validate_request(request):
    if (
        request.get("schema") != 1
        or request.get("cadence") != 1
        or not _integer(request.get("max_steps"), minimum=1)
        or not _integer(request.get("history"))
        or request.get("policy") not in _POLICIES
    ):
        raise ValueError("history requests require schema=1, cadence=1 and a supported policy/horizon/history")
    fixture = request.get("fixture", {})
    nodes, opinions, edges = fixture.get("nodes", []), fixture.get("opinions", []), fixture.get("edges", [])
    if (
        len(nodes) < 2
        or nodes != list(range(len(nodes)))
        or any(type(v) is not int for v in nodes)
        or len(opinions) != len(nodes)
        or not np.isfinite(np.asarray(opinions, dtype=float)).all()
        or np.any(np.abs(np.asarray(opinions, dtype=float)) > 1)
    ):
        raise ValueError("history fixture requires dense node IDs and finite opinions in [-1,1]")
    seen = set()
    for edge in edges:
        if (
            not isinstance(edge, (list, tuple))
            or len(edge) != 2
            or any(not _integer(v) or v >= len(nodes) for v in edge)
            or edge[0] == edge[1]
            or tuple(edge) in seen
        ):
            raise ValueError("invalid or duplicate history fixture edge")
        seen.add(tuple(edge))
    for name in ("alpha", "q", "p", "epsilon"):
        value = request.get(name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            or (name != "epsilon" and value > 1)
        ):
            raise ValueError(f"invalid history request parameter: {name}")
    for name in ("seed1", "seed2"):
        try:
            value = int(request[name], 0)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid history RNG seed: {name}") from error
        if not 0 <= value < 2**64:
            raise ValueError(f"history RNG seed outside uint64: {name}")


def read_history(path, request):
    """Read legacy or current transport records and authenticate their physical ledger.

    Every update, successful edge replacement and the natural-stop clock must
    be present.  This reader does not reassign producer provenance or add a
    missing seed to an archived record.
    """
    _validate_request(request)
    initial = done = None
    opinions, rewires, stable = [], [], 0
    nodes = request["fixture"]["nodes"]
    edges = set(map(tuple, request["fixture"]["edges"]))
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            kind = row.get("type")
            if kind == "initial" and initial is None and not opinions:
                physical = row["initial"]
                expected = request["fixture"]
                if (
                    physical["step"] != 0
                    or physical["nodes"] != nodes
                    or physical["opinions"] != expected["opinions"]
                    or physical["edges"] != [list(edge) for edge in sorted(edges)]
                ):
                    raise ValueError("actual history initialization differs from the requested fixture")
                if (
                    not row.get("initial_rng")
                    or not physical["posts"]
                    or len(physical["counters"]) != len(nodes)
                    or len(physical["sums"]) != len(nodes)
                ):
                    raise ValueError("history has an incomplete initial-state certificate")
                initial = row
                opinions.append(physical["opinions"])
            elif kind == "step" and initial is not None and done is None:
                if (
                    stable == 61
                    or not _integer(row.get("step"), minimum=1)
                    or row["step"] != len(opinions)
                    or row["step"] > request["max_steps"]
                    or len(row["opinions"]) != len(nodes)
                ):
                    raise ValueError("history contains missing, malformed or post-stop updates")
                changes = row["rewires"] or []
                actors = set()
                for change in changes:
                    actor, old, new = (change[name] for name in ("agent", "unfollow", "follow"))
                    if (
                        any(not _integer(v) or v >= len(nodes) for v in (actor, old, new))
                        or actor in actors
                        or (actor, old) not in edges
                        or (actor, new) in edges
                        or actor == new
                    ):
                        raise ValueError("history contains an invalid successful rewiring ledger")
                    actors.add(actor)
                    edges.remove((actor, old))
                    edges.add((actor, new))
                delta = row["max_opinion_change"]
                if (
                    isinstance(delta, bool)
                    or not isinstance(delta, (int, float))
                    or not math.isfinite(delta)
                    or delta < 0
                ):
                    raise ValueError("invalid history opinion-change statistic")
                opinions.append(row["opinions"])
                rewires.append(changes)
                stable = stable + 1 if not changes and delta < 1e-7 else 0
            elif kind == "done" and initial is not None and done is None:
                done = row
            else:
                raise ValueError("invalid history record order")
    if (
        initial is None
        or done is None
        or not _integer(done.get("stop_step"), minimum=1)
        or done["stop_step"] != len(opinions) - 1
        or not 0 < done["stop_step"] <= request["max_steps"]
    ):
        raise ValueError("history lacks a complete terminal receipt")
    if done.get("stop_reason") not in ("natural_stop", "max_steps"):
        raise ValueError("invalid history stop reason")
    if done["stop_reason"] == "max_steps" and done["stop_step"] != request["max_steps"]:
        raise ValueError("history stopped before its declared horizon")
    if (done["stop_reason"] == "natural_stop") != (stable == 61):
        raise ValueError("history terminal receipt disagrees with its natural-stop clock")
    for name in ("native_seconds", "model_seconds"):
        value = done.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("invalid history execution timing")
    values = np.asarray(opinions, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(np.abs(values) > 1 + 1e-12):
        raise ValueError("history contains nonfinite or out-of-domain opinions")
    return initial, done, values, rewires


class _GraphReplay:
    def __init__(self, initial, rewires):
        self.nodes, self.initial = initial["nodes"], set(map(tuple, initial["edges"]))
        self.rewires = rewires
        self.step, self.edges = 0, set(self.initial)

    def __call__(self, step):
        step = operator.index(step)
        if not 0 <= step <= len(self.rewires):
            raise ValueError("requested graph state is outside the saved history")
        if step < self.step:
            self.step, self.edges = 0, set(self.initial)
        for changes in self.rewires[self.step : step]:
            for change in changes:
                actor, old, new = (change[name] for name in ("agent", "unfollow", "follow"))
                self.edges.remove((actor, old))
                self.edges.add((actor, new))
        self.step = step
        graph = nx.DiGraph()
        graph.add_nodes_from(self.nodes)
        graph.add_edges_from(sorted(self.edges))
        return graph


def _endpoint_pathway(binary, nodes, edges, opinions, epsilon):
    request = dict(fixture=dict(nodes=nodes, edges=edges, opinions=opinions), epsilon=epsilon)
    result = run_jsonl(executable_path(binary), json.dumps(request, allow_nan=False), arguments=("measure",))
    return json.loads(result)


def measure_history(path, request, binary) -> dict[str, Any]:
    """Measure one retained history using the canonical B4081 definitions.

    The returned summary/trajectories/degrees/initial representation retains the
    pilot's saved-field meanings.  Four Figure-5 scalar aliases are provided as
    well; execution wall time remains the caller's ``execute_history`` result.
    The native endpoint uses SMP's public observable, not a Python substitute.
    """
    initial, done, opinions, rewires = read_history(path, request)
    replay = _GraphReplay(initial["initial"], rewires)
    record = MeasurementRecord(opinions, done["stop_step"], request["epsilon"], replay)
    steps, homophily, polarization, subjective = MeasurementEvaluator().indices(record)
    terminal = replay(done["stop_step"])
    adjacency = nx.to_numpy_array(terminal, nodelist=initial["initial"]["nodes"], dtype=np.int64)
    indegree, outdegree = adjacency.sum(axis=0), adjacency.sum(axis=1)
    active = calc_active_step(steps, subjective, 0.98, 0.75)[1]
    native = _endpoint_pathway(
        binary, initial["initial"]["nodes"], sorted(replay.edges), opinions[-1].tolist(), request["epsilon"]
    )
    count = sum(map(len, rewires))
    time_sum = sum(step * len(events) for step, events in enumerate(rewires, 1))
    mean_time = time_sum / count if count else None
    triads = int(get_triads_stats(adjacency)[0])
    summary = dict(
        stop_step=done["stop_step"],
        stop_reason=done["stop_reason"],
        native_seconds=done["native_seconds"],
        model_seconds=done["model_seconds"],
        model_seconds_per_step=done["model_seconds"] / done["stop_step"],
        native_seconds_per_step=done["native_seconds"] / done["stop_step"],
        ip=float(polarization[-1]),
        is_index=float(subjective[-1]),
        ih=float(homophily[-1]),
        iw=pathway_index(polarization, homophily),
        active_step=active,
        opinion_peak_count=opinion_peak_count(opinions[-1]),
        opinion_variance=float(opinions[-1].var()),
        rewires=count,
        mean_rewire_step=mean_time,
        triads=triads,
        outdegree_mean=float(outdegree.mean()),
        outdegree_std=float(outdegree.std()),
        indegree_std=float(indegree.std()),
        **native,
        initial_physical_sha256=fingerprint(initial["initial"]),
        initial_rng_sha256=fingerprint(initial["initial_rng"]),
        rewiring_events=count,
        closed_triads=triads,
        normalized_rewiring_time=mean_time / active if active > 0 and mean_time is not None else None,
        subjective_index_auc=float(piecewise_linear_integral_trapz(steps / active, subjective, 0.0, 1.0))
        if active > 0
        else None,
    )
    trajectories = [
        dict(step=int(step), ip=float(pi), is_index=float(si), ih=float(hi))
        for step, pi, si, hi in zip(steps, polarization, subjective, homophily, strict=True)
    ]
    degrees = [
        dict(node=i, indegree=int(a), outdegree=int(b))
        for i, (a, b) in enumerate(zip(indegree, outdegree, strict=True))
    ]
    return dict(summary=summary, trajectories=trajectories, degrees=degrees, initial=initial)


def history_measurement_protocol() -> dict[str, Any]:
    """Describe scientific methods separately from source/version provenance."""
    import common.numerics
    import ehk.analysis.trajectories as trajectory_module
    import ehk.metrics
    import ehk.micro.observables as observable_module

    metrics = Path(ehk.metrics.__file__).parent
    numerics = Path(common.numerics.__file__).parent
    return dict(
        schema=1,
        protocol="ehk-history-canonical-B4081-v1",
        numerical_protocol=asdict(METRIC_PROTOCOL),
        method=dict(
            recording="every completed update; float64 opinions; exact successful directed rewiring ledger",
            graph_order="sorted node/edge IDs at measurement only",
            active_threshold=0.98,
            min_inactive_value=0.75,
            rewiring_events="all successful replacements in the complete retained observation window",
            normalized_rewiring_time="full-window mean completed event step / positive active_step; otherwise missing",
            subjective_index_auc="piecewise-linear integral of I_s over normalized activity time [0,1]; nonpositive activity missing",
            closed_triads="terminal directed transitive two-path closures sum((A@A)*A), including multiplicity",
            native_endpoint="smp/observables.MeasurePathway; endpoint only, not first passage",
        ),
        provenance=dict(
            versions=dict(
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, networkx=nx.__version__
            ),
            metric_sources={path.name: sha(path) for path in sorted(metrics.glob("*.py"))
                            if not path.name.startswith("._")},
            numerics_sources={path.name: sha(path) for path in sorted(numerics.glob("*.py"))
                              if not path.name.startswith("._")},
            history_source_sha256=sha(Path(__file__)),
            observable_source_sha256=sha(Path(observable_module.__file__)),
            figure5_auc_source_sha256=sha(Path(trajectory_module.__file__)),
        ),
    )
