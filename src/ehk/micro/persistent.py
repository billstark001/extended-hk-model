"""Run persistent SMP jobs with resumable records and graceful cancellation."""

import json
import os
import re
import subprocess
from pathlib import Path

from common.experiments.plans import freeze_manifest
from common.io.json import canonical
from common.io.references import resolve_path
from common.runtime.process import cancellation_event
from ehk.domain import ArmObservation, PersistentJob, PolicyChange, ResearchFrame, ScenarioMetadata, parse_dataclass


def _stop(process, job_path):
    if process.poll() is not None:
        process.communicate()
        return
    Path(str(job_path) + ".cancel").touch()
    try:
        process.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()


def _validate_summary(summary: ArmObservation, metadata: ScenarioMetadata, steps, directory, exposure_trace, *, fixed_horizon=True):
    points = summary.endpoints
    expected_steps = list(steps)
    if not fixed_horizon:
        if summary.stop_reason not in ("horizon", "halt") or not steps[0] <= summary.stopped_at <= steps[-1]:
            raise ValueError(f"incomplete persistent observation window: {directory}")
        if summary.stop_reason == "horizon" and summary.stopped_at != steps[-1]:
            raise ValueError(f"incomplete persistent observation window: {directory}")
        expected_steps = [step for step in steps if step <= summary.stopped_at]
        if expected_steps[-1] != summary.stopped_at:
            expected_steps.append(summary.stopped_at)
    if (
        (fixed_horizon and (summary.stop_reason != "horizon" or summary.stopped_at != steps[-1]))
        or [point.step for point in points] != expected_steps
        or [point.relative_step for point in points] != [step - steps[0] for step in expected_steps]
        or len(summary.final_opinions) != metadata.NodeCount
    ):
        raise ValueError(f"incomplete persistent observation window: {directory}")
    previous = steps[0]
    for point in points:
        step = point.step
        if point.exposure.updates != (step - previous) * metadata.NodeCount:
            raise ValueError(f"invalid persistent exposure denominator: {directory}")
        previous = step
    if not (directory / "trajectory.json").is_file() or not any(directory.glob("finished*")):
        raise ValueError(f"missing completed SMP record: {directory}")
    if exposure_trace is not None:
        receipt = summary.exposure_trace
        if receipt is None:
            raise ValueError("native observer omitted the requested exposure receipt")
        if (
            resolve_path(receipt.path, base=directory if getattr(receipt, "path_base", None) == "run"
                         else directory.parent) != exposure_trace
            or not exposure_trace.is_file()
            or receipt.updates != sum(point.exposure.updates for point in points)
            or receipt.slots != sum(point.exposure.recommended for point in points)
        ):
            raise ValueError(f"invalid persistent exposure trace receipt: {directory}")


def observe_persistent(
    binary, base_path, metadata: ScenarioMetadata, steps, *, policy_change: PolicyChange | None = None,
    fixed_horizon=True, exposure_trace=None
):
    """Execute one native ``smp --job`` and return its online observations.

    The job and full raw history live in ``base_path``. Repeating the exact job
    resumes its latest physical checkpoint, including policy and observation
    state. Independent paired arms use the same initial RNG and replay their
    common prefix. Worker cancellation signals SMP and waits for its checkpoint.
    """
    binary, base_path = Path(binary).resolve(), Path(base_path).resolve()
    if not binary.is_file():
        raise FileNotFoundError(binary)
    if not os.access(binary, os.X_OK):
        raise PermissionError(f"binary is not executable: {binary}")
    name = metadata.UniqueName
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", name) or name in (".", ".."):
        raise ValueError("persistent SMP job needs a valid UniqueName")
    steps = list(steps)
    if (
        not steps
        or any(type(step) is not int or step < 0 for step in steps)
        or any(left >= right for left, right in zip(steps, steps[1:]))
    ):
        raise ValueError("persistent observation steps must be increasing nonnegative integers")
    if type(fixed_horizon) is not bool:
        raise ValueError("fixed_horizon must be boolean")
    directory = base_path / name
    if exposure_trace is not None:
        exposure_trace = Path(exposure_trace).resolve()
    job = PersistentJob(base_path="..", path_base="job", metadata=metadata, observe_at=tuple(steps),
                        fixed_horizon=fixed_horizon, policy_change=policy_change,
                        # Native jobs have their own declared run anchor. A
                        # catalog URI is not part of SMP's job protocol.
                        exposure_trace=Path(os.path.relpath(exposure_trace, directory)).as_posix() if exposure_trace else None,
                        trace_start=steps[0] if exposure_trace else None)
    job_path = base_path / ".jobs" / (name + ".json")
    if job_path.exists():
        # Preserve old job bytes. The native adapter normalizes the old job and
        # snapshot in memory using the same explicit root map.
        wire = json.loads(job_path.read_text())
        if "summary_path" in wire:
            from common.runtime.failures import ProtocolError
            raise ProtocolError("binding or manifest changed; explicit job output-protocol migration is required")
        saved = parse_dataclass(PersistentJob, wire)
        old_base = resolve_path(saved.base_path, base=job_path.parent)
        old_run = old_base / name
        old_trace = (resolve_path(saved.exposure_trace, base=old_run)
                     if saved.exposure_trace is not None else None)
        def science(value):
            return canonical((value.metadata, value.observe_at, value.fixed_horizon,
                              value.policy_change, value.trace_start, value.result_protocol))
        if science(saved) != science(job) or old_base != base_path or old_trace != exposure_trace:
            from common.runtime.failures import ProtocolError
            raise ProtocolError(f"binding or manifest changed: {job_path}; use a new run")
    else:
        freeze_manifest(job_path, job)
    cancel_path = Path(str(job_path) + ".cancel")
    cancel_path.unlink(missing_ok=True)
    directory.mkdir(parents=True, exist_ok=True)
    stop = cancellation_event()
    if stop is not None and stop.is_set():
        raise KeyboardInterrupt("task execution cancelled")
    with (directory / "smp.log").open("ab") as log:
        process = subprocess.Popen(
            [str(binary), "--job", str(job_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=log,
            start_new_session=os.name == "posix",
            text=True,
            encoding="utf-8",
        )
        try:
            while True:
                if stop is not None and stop.is_set():
                    raise KeyboardInterrupt("task execution cancelled")
                try:
                    output, _ = process.communicate(timeout=0.1)
                    returncode = process.returncode
                    break
                except subprocess.TimeoutExpired:
                    pass
            if returncode == 130:
                raise KeyboardInterrupt(f"SMP job interrupted: {name}")
            if returncode:
                raise subprocess.CalledProcessError(returncode, process.args, stderr=f"see {directory / 'smp.log'}")
        except BaseException:
            _stop(process, job_path)
            raise
    message = parse_dataclass(ResearchFrame, json.loads(output))
    if message.type != "research_result" or message.protocol != "smp-research-result-v1":
        raise ValueError("native research result has an invalid protocol")
    summary = message.result
    _validate_summary(summary, metadata, steps, directory, exposure_trace, fixed_horizon=fixed_horizon)
    from smp_bindings.storage import validate_storage_ready

    validate_storage_ready(binary, base_path, name, step=summary.stopped_at, stop_reason=summary.stop_reason)
    summary.run_directory = str(directory)
    return summary
