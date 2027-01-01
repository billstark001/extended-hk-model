"""Distinguish completed, parameter-matching records from interrupted writes."""

import json
import math
from collections.abc import Mapping
from typing import Any, cast
from zipfile import BadZipFile

import numpy as np

from common.io.records import read_record
from common.runtime.failures import ProtocolError
from common.runtime.storage import storage_error
from common.types import PathInput
from theory.types import ConservationDiagnostics, MicroRecord, PairTask, Task, TaskKind

from .records import read_micro
from .relaxation import micro_limits, validate_relaxation


def conservation(diagnostics: ConservationDiagnostics) -> None:
    values = [diagnostics[name] for name in ("max_node_mass_residual", "max_fixed_degree_residual")]
    if not all(np.isfinite(v) and v <= 1e-8 for v in values):
        raise ValueError("invalid conservation diagnostics")


def final_measure_state(arrays, parameters) -> None:
    """Validate both declared comparison cells and the moving native state."""
    bins, degree = parameters["bins"], parameters["degree"]
    rho, edge = (arrays[name] for name in ("final_rho", "final_edge"))
    if (
        rho.shape != (bins,) or edge.shape not in ((bins * bins,), (bins, bins))
        or not all(np.isfinite(value).all() for value in (rho, edge))
        or np.any(rho < 0) or np.any(edge < 0)
        or not np.isclose(rho.sum(), 1, rtol=0, atol=1e-8)
        or not np.allclose(edge.reshape(bins, bins).sum(axis=1), degree * rho, rtol=0, atol=1e-8)
    ):
        raise ValueError("invalid final comparison state")
    if parameters.get("opinion_method", "measure") == "measure_moving":
        positions, masses, edge = (arrays["final_native_" + name] for name in ("positions", "masses", "edge"))
        size = 2 * bins
        if (
            positions.shape != (size,) or masses.shape != (size,)
            or edge.shape not in ((size * size,), (size, size))
            or not all(np.isfinite(value).all() for value in (positions, masses, edge))
            or np.any(np.abs(positions) > 1) or np.any(masses < 0) or np.any(edge < 0)
            or not np.isclose(masses.sum(), 1, rtol=0, atol=1e-8)
            or not np.allclose(edge.reshape(size, size).sum(axis=1), degree * masses, rtol=0, atol=1e-8)
        ):
            raise ValueError("invalid native moving final state")


def micro_endpoint(task: Mapping[str, Any], result: Mapping[str, Any]) -> float:
    """Authenticate a natural terminal observation without relabeling old prefixes."""
    p = task["parameters"]
    maximum = math.ceil(p["horizon"] / (p["alpha"] * p["dt"]) - 1e-12)
    if "micro_stopping" not in task:
        return float(maximum * p["dt"])
    minimum, limit = micro_limits(task)
    stop = result.get("stopping", {})
    executed, stable = stop.get("executed_steps"), stop.get("stable_steps")
    if (
        maximum > limit or stop.get("mode") != "ehk_natural" or stop.get("max_steps") != maximum
        or not isinstance(executed, int) or isinstance(executed, bool) or not minimum <= executed <= maximum
        or not isinstance(stable, int) or isinstance(stable, bool) or not 0 <= stable <= executed
    ):
        raise ValueError("missing or invalid microscopic stopping evidence")
    if stop.get("stop_reason") == "halt":
        if stable <= 60:
            raise ValueError("natural stop requires 61 consecutive stable updates")
    elif stop.get("stop_reason") == "horizon":
        if executed != maximum or stable > 60:
            raise ValueError("incomplete microscopic horizon")
    else:
        raise ValueError("unknown microscopic stop reason")
    frames = result.get("frames", [])
    if not frames or frames[-1].get("step") != executed:
        raise ValueError("microscopic stopping endpoint differs from its observation")
    final = frames[-1]
    if (
        np.asarray(final.get("rho", [])).size != p["bins"]
        or np.asarray(final.get("edge", [])).size != p["bins"] ** 2
        or np.asarray(final.get("microscopic_opinions", [])).size != p["population"]
    ):
        raise ValueError("natural terminal observation lacks complete microscopic fields")
    return float(executed * p["dt"])


def cached(path: PathInput, task: Task | PairTask, kind: TaskKind) -> bool:
    """Invalid/truncated records are rerun; a different task is never overwritten."""
    try:
        if kind == "measure":
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(str(archive["metadata"]))
                # Force ZIP decompression/CRC checks, including final-state fields.
                arrays = {name: archive[name] for name in archive.files}
            diagnostics = json.loads(str(arrays["diagnostics"]))
            conservation(diagnostics)
            time = arrays["time"]
            for name in ("node_energy", "edge_energy", "tau"):
                if arrays[name].shape != time.shape or not np.all(np.isfinite(arrays[name])):
                    raise ValueError(f"invalid {name} series")
            options, p = task.get("request_options", {}), task["parameters"]
            if options.get("final_snapshot_fields", ("rho", "edge")) or any(
                name.startswith("final_") for name in arrays
            ):
                final_measure_state(arrays, p)
            if time.ndim != 1 or not len(time) or not np.all(np.isfinite(time)):
                raise ValueError("missing time series")
            expected = math.ceil(p["horizon"] / (p["alpha"] * p["dt"]) - 1e-12)
            executed = diagnostics["executed_steps"]
            if isinstance(executed, bool) or int(executed) != executed or not 1 <= executed <= expected:
                raise ValueError("invalid executed step count")
            stopping = options.get("stopping", {})
            mode = stopping.get("mode", "fixed_steps").strip().lower()
            if executed < expected and (
                mode not in ("state", "energy", "state_and_energy", "state_or_energy")
                or diagnostics.get("converged") is not True
                or diagnostics.get("stop_reason") != "converged_" + mode
            ):
                raise ValueError("partial trajectory is not a completed result")
            if (
                not np.isclose(time[0], 0, rtol=0, atol=1e-12) or not np.all(np.diff(time) > 0)
                or not np.isclose(time[-1], executed * p["dt"])
                or not np.allclose(arrays["tau"], p["alpha"] * time, rtol=0, atol=1e-10)
            ):
                raise ValueError("incomplete recorded endpoint")
        else:
            record = read_record(path)
            metadata = record["task"]
            if metadata != task:
                raise ProtocolError(f"cache protocol differs: {path}")
            result: Mapping[str, Any] = record["result"]
            if kind != "pair":
                result = read_micro(path, record=cast(MicroRecord, record))["result"]
            p = task["parameters"]
            endpoint = micro_endpoint(task, result) if kind == "micro" else (
                math.ceil(p["horizon"] / (p["alpha"] * p["dt"]) - 1e-12) * p["dt"]
            )
            if "relaxation" in task:
                endpoint = validate_relaxation(task, result)
            if kind == "micro" and task.get("execution") == "micro_only":
                if any(
                    name not in frame
                    for frame in result["frames"]
                    for name in ("exact_node_energy", "exact_edge_energy")
                ):
                    raise ValueError("independent microscopic trace lacks exact energies")
                traces: tuple[Any, ...] = (result["frames"],)
            else:
                conservation(result["pair"]["diagnostics"])
                traces = (result["pair"]["frames"],) if kind == "pair" else (result["frames"], result["pair"]["frames"])
            for frames in traces:
                time = np.asarray([frame["time"] for frame in frames], dtype=float)
                if (
                    not len(time) or not np.all(np.isfinite(time))
                    or not np.isclose(time[0], 0, rtol=0, atol=1e-12)
                    or not np.all(np.diff(time) > 0)
                    or not np.isclose(time[-1], endpoint)
                ):
                    raise ValueError("incomplete recorded endpoint")
                if any(
                    not np.isfinite(frame.get("exact_" + name, frame.get(name)))
                    for frame in frames
                    for name in ("node_energy", "edge_energy")
                ):
                    raise ValueError("invalid energy series")
    except (OSError, EOFError, ValueError, KeyError, TypeError, BadZipFile, RuntimeError) as error:
        if storage_error(error):
            raise  # A disconnected volume must not trigger recomputation.
        print(f"incomplete cache; rerun {task['id']}: {error}", flush=True)
        # Even incomplete caches with readable metadata cannot mix protocols.
        if "metadata" in locals() and metadata != task:
            raise ProtocolError(f"cache protocol differs: {path}") from error
        return False
    if metadata != task:
        raise ProtocolError(f"cache protocol differs: {path}")
    return True
