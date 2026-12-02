"""Shared progress and bounded, workload-aware ETA estimates without model imports."""

from common.runtime.concurrency import validate_concurrency

from collections import Counter, deque
import heapq
import json
import math
from statistics import fmean
import sys
import threading
import time
from pathlib import Path
from typing import Any


def duration(seconds):
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {seconds:02d}s"


class _Costs:
    """Bounded service-time history; cache/failure latency is not training data."""

    def __init__(self, *, grouped=False):
        self.samples: deque[tuple[Any, int, Any, float]] = deque(maxlen=256)
        self.grouped = grouped

    def observe(self, identifier, position, group, seconds):
        self.samples.append((identifier, position, group, max(0., seconds)))

    @staticmethod
    def _mean(values):
        # Preserve occasional slow jobs, including ones just outside the recent
        # window. Do not trim them as outliers or use a misleading median.
        values = list(values)
        if not values:
            return None
        if len(values) >= 16:
            old, recent = values[-64:-8], values[-8:]
            if old and (min(recent) > 2 * max(old) or max(recent) < .5 * min(old)):
                return fmean(recent)
        return .25 * fmean(values) + .375 * fmean(values[-64:]) + .375 * fmean(values[-16:])

    def cycle(self):
        if self.grouped or len(self.samples) < 6:
            return None
        by_position = {position: seconds for _, position, _, seconds in self.samples}
        end = max(by_position)
        start = end
        while start - 1 in by_position:
            start -= 1
        values = [by_position[p] for p in range(start, end + 1)]
        for period in range(2, min(64, len(values) // 3) + 1):
            block = values[-3 * period:]
            means = [fmean(block[phase::period]) for phase in range(period)]
            if max(means) < 1.5 * max(min(means), 1e-9):
                continue
            error = sum((value - means[index % period]) ** 2 for index, value in enumerate(block))
            center = fmean(block)
            baseline = sum((value - center) ** 2 for value in block)
            stable = all(abs(value - means[index % period]) <= .35 * max(means[index % period], 1e-9)
                         for index, value in enumerate(block))
            if stable and baseline and error <= .2 * baseline:
                offset = end + 1 - len(block)
                return period, {(offset + phase) % period: means[phase] for phase in range(period)}
        return None

    def costs(self, task, cycle):
        selected = list(self.samples)
        if self.grouped:
            selected = [sample for sample in selected if sample[2] == task["group"]]
        elif cycle is not None:
            selected = [sample for sample in selected if sample[1] % cycle[0] == task["position"] % cycle[0]]
        return [sample[3] for sample in selected]

    def _parent_pools(self, task):
        """Yield the nearest observed tuple parents before the global pool."""
        group = task["group"]
        if self.grouped and isinstance(group, tuple):
            for width in range(len(group) - 1, 0, -1):
                prefix = group[:width]
                values = [seconds for _, _, candidate, seconds in self.samples
                          if isinstance(candidate, tuple) and candidate[:width] == prefix]
                if len(values) >= 4:
                    yield values, "parent"
        yield [sample[3] for sample in self.samples], "global"

    def estimate(self, task, cycle):
        """Return a cost and its provenance; empty groups borrow after warmup."""
        local = self.costs(task, cycle)
        value = self._mean(local)
        if value is None:
            if len(self.samples) < 4:
                return None, "cold"
            prior, source = next(self._parent_pools(task))
            return self._mean(prior), source + "_prior"
        if self.grouped:
            prior = self._mean(next(self._parent_pools(task))[0])
            return (len(local) * value + 2 * prior) / (len(local) + 2), "local"
        return (cycle[1][task["position"] % cycle[0]] if cycle is not None else value), "local"

    def predict(self, task, cycle):
        return self.estimate(task, cycle)[0]

    def residual_estimate(self, task, elapsed, cycle):
        # Conditioning on surviving the elapsed time avoids subtracting an
        # unconditional mean from a long-running job. Borrowed empirical tails
        # and age-based extrapolations are reported separately from local data.
        support = [seconds - elapsed for seconds in self.costs(task, cycle) if seconds > elapsed]
        if support:
            return self._mean(support), "local_tail"
        if len(self.samples) < 4:
            return None, "cold"
        pools = list(self._parent_pools(task))
        for values, source in pools:
            support = [seconds - elapsed for seconds in values if seconds > elapsed]
            if support:
                return self._mean(support), source + "_tail"
        scale = self._mean(pools[0][0])
        # Once all observed services have been exceeded, the tail is not
        # identified. This deliberately labelled heuristic stays positive and
        # grows with the overrun age; it is not a confidence or survival bound.
        return max(scale, elapsed * .25, .001), "extrapolated"

    def residual(self, task, elapsed, cycle):
        return self.residual_estimate(task, elapsed, cycle)[0]


class Progress:
    """Thread-safe event sink and optional heartbeat context manager.

    Declared groups describe cost strata, not scientific outcome strata. Without
    them, only three stable cycles in submission order permit phase prediction.
    A batch whose native service starts are unavailable uses rough throughput;
    queued wall spans are never learned as individual task durations.

    Coverage counters include reused results; remaining work and ETA exclude
    finished tasks, and reuse without a service start does not train costs.
    """

    def __init__(self, total, *, identifiers=None, groups=None, concurrency=1, label="", interval=10,
                 min_interval=0, stream=None, clock=time.monotonic, batch=False):
        validate_concurrency(concurrency)
        if (type(total) is not int or total < 0 or type(concurrency) is not int or concurrency < 1
                or not math.isfinite(interval) or interval <= 0
                or not math.isfinite(min_interval) or min_interval < 0):
            raise ValueError("nonnegative total/min_interval and positive concurrency/interval required")
        self.total, self.stream, self.clock = total, sys.stderr if stream is None else stream, clock
        self.order = list(identifiers) if identifiers is not None else []
        if identifiers is not None and (len(self.order) != total or len(set(self.order)) != total):
            raise ValueError("ordered identifiers must be unique and match total")
        self.declared = identifiers is not None
        self.positions = {identifier: position for position, identifier in enumerate(self.order)}
        self.groups = dict(groups or {})
        self.concurrency, self.label, self.interval, self.min_interval = concurrency, label, interval, min_interval
        self.batch = batch
        self.started = clock()
        self.starts, self.finished = {}, set()
        self.states: Counter[str] = Counter()
        self.computed = 0
        self.costs = _Costs(grouped=groups is not None)
        self.batch_started = None
        self.batch_finishes: deque[float] = deque(maxlen=128)
        self.last_emitted = None
        self.output_error = None
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None

    def bind_concurrency(self, concurrency):
        """Use the scheduler's actual capacity, including for a caller-owned sink."""
        validate_concurrency(concurrency)
        with self.lock:
            self.concurrency = concurrency

    def __enter__(self):
        if self.thread is not None:
            raise RuntimeError("progress heartbeat is already active")
        self.emit()
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._heartbeat, name="task-progress", daemon=True)
        self.thread.start()
        return self

    def _heartbeat(self):
        while not self.stop_event.wait(self.interval):
            self.emit()

    def close(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
            self.thread = None

    def __exit__(self, kind, value, traceback):
        self.close()
        self.emit()

    def _register(self, identifier):
        if identifier not in self.positions:
            if self.declared or len(self.order) >= self.total:
                raise ValueError("progress event is outside its declared task set")
            self.positions[identifier] = len(self.order)
            self.order.append(identifier)

    def event(self, identifier, state):
        with self.lock:
            if state not in ("running", "queued", "complete", "cached", "failed", "deferred", "retrying"):
                return
            self._register(identifier)
            if identifier in self.finished:
                return
            now = self.clock()
            if state in ("running", "queued"):
                if identifier in self.starts:
                    return
                self.starts[identifier] = now
                if self.batch and self.batch_started is None:
                    self.batch_started = now
                mark, state = ("QUEUE", "queued") if self.batch else ("RUN", state)
                self._emit(now, f"{mark} {identifier} | {state}", force=len(self.starts) == 1)
                return
            if state == "retrying":
                self._emit(now, f"RETRY {identifier}", force=True)
                return
            self.finished.add(identifier)
            self.states[state] += 1
            span = max(0., now - self.starts.get(identifier, now))
            if state == "complete" and identifier in self.starts:
                self.computed += 1
                if self.batch:
                    self.batch_finishes.append(now)
                else:
                    self.costs.observe(identifier, self.positions[identifier], self.groups.get(identifier), span)
            mark = {"complete": "OK", "cached": "CACHE", "failed": "FAIL", "deferred": "WAIT"}[state]
            self._emit(now, f"{mark} {identifier} | {state} | {duration(span)}",
                       force=state in ("failed", "deferred") or len(self.finished) == self.total)

    def _tasks(self):
        order = self.order + [("pending", position) for position in range(len(self.order), self.total)]
        return {identifier: dict(identifier=identifier, position=position, group=self.groups.get(identifier))
                for position, identifier in enumerate(order)}

    def snapshot(self):
        with self.lock:
            now = self.clock()
            active = {identifier: start for identifier, start in self.starts.items() if identifier not in self.finished}
            cycle = self.costs.cycle()
            tasks = self._tasks()
            imputed, borrowed_tails, extrapolated = set(), set(), set()
            if self.batch:
                count = len(self.batch_finishes)
                if count >= max(2, self.concurrency) and self.batch_started is not None:
                    bound = self.batch_finishes.maxlen or 128
                    baseline = self.batch_started if count < bound else self.batch_finishes[0]
                    service = self.concurrency * (self.batch_finishes[-1] - baseline) / max(1, count - (count == bound))
                else:
                    service = None
                forecast = remaining_work(tasks, self.finished, {}, lambda task: service,
                                          self.concurrency, now=now, overhead=1.)
                if active and service is not None and now - self.batch_finishes[-1] >= service:
                    if count >= max(4, self.concurrency):
                        age = now - self.batch_finishes[-1]
                        estimate = max(forecast["known_remaining_seconds"], service, age * .25, .001)
                        forecast.update(estimated_remaining_seconds=estimate, known_remaining_seconds=estimate,
                                        active_estimate_overruns=1)
                        extrapolated.add("batch")
                    else:
                        forecast.update(estimated_remaining_seconds=None, active_estimate_overruns=1,
                                        unknown_cost_tasks=max(1, forecast["unknown_cost_tasks"]))
                quality = "batch throughput (rough; service starts unobserved)" if service is not None else "pending batch observations"
            else:
                predictions = {}
                def predict(task):
                    key = ("group", task["group"]) if self.costs.grouped else (
                        ("phase", task["position"] % cycle[0]) if cycle is not None else ("global",))
                    if key not in predictions:
                        predictions[key] = self.costs.estimate(task, cycle)
                    value, source = predictions[key]
                    if source.endswith("_prior"):
                        imputed.add(task["identifier"])
                    return value
                def residual(task, elapsed):
                    value, source = self.costs.residual_estimate(task, elapsed, cycle)
                    if source == "extrapolated":
                        extrapolated.add(task["identifier"])
                    elif source in ("parent_tail", "global_tail"):
                        borrowed_tails.add(task["identifier"])
                    return value
                forecast = remaining_work(tasks, self.finished, active, predict, self.concurrency,
                                          now=now, overhead=1.,
                                          residual=residual)
                forecast["active_estimate_overruns"] += len(extrapolated)
                quality = (f"periodic ({cycle[0]} tasks; at least 3 stable cycles)" if cycle is not None else
                           "grouped recent mean (rough)" if self.costs.grouped else "recent mean (rough)")
                if not self.costs.samples and len(self.finished) != self.total:
                    quality = "pending service observations"
            if forecast["active_estimate_overruns"]:
                quality += "; active tail extrapolated (rough)" if extrapolated else "; active tail unsupported"
            if imputed:
                quality += f"; {len(imputed)} costs imputed from prior"
            if borrowed_tails:
                quality += f"; {len(borrowed_tails)} active tails borrowed"
            reused = self.states["cached"] + self.states["complete"] - self.computed
            return dict(total=self.total, done=len(self.finished), completed=self.states["complete"],
                        cached=self.states["cached"], failed=self.states["failed"], deferred=self.states["deferred"],
                        reused=reused, remaining=self.total - len(self.finished),
                        active=min(self.concurrency, len(active)) if self.batch else len(active),
                        running_tasks=tuple(active), elapsed_seconds=max(0., now - self.started),
                        successful_samples=len(self.costs.samples), periodic_tasks=cycle[0] if cycle is not None else None,
                        imputed_cost_tasks=len(imputed), borrowed_active_tail_tasks=len(borrowed_tails),
                        extrapolated_active_tasks=len(extrapolated),
                        estimate_quality=quality, reporting_error=self.output_error, **forecast)

    def _emit(self, now, message="progress", *, force=False):
        if self.output_error is not None:
            return
        if not force and self.last_emitted is not None and now - self.last_emitted < self.min_interval:
            return
        snapshot = self.snapshot()
        eta = snapshot["estimated_remaining_seconds"]
        prefix = f"[{self.label}] " if self.label else ""
        reused = f" | reused {snapshot['reused']}" if snapshot["reused"] else ""
        try:
            print(f"{prefix}[{snapshot['done']}/{self.total}] {message}{reused}"
                  f" | remaining {snapshot['remaining']} | active {snapshot['active']}"
                  f" | elapsed {duration(snapshot['elapsed_seconds'])} | ETA {duration(eta) if eta is not None else 'pending'}"
                  f" | {snapshot['estimate_quality']}", file=self.stream, flush=True)
        except (OSError, ValueError) as error:
            # Monitoring must not turn an already committed scientific result
            # into a failure or replace the exception being unwound.
            self.output_error = f"{type(error).__name__}: {error}"
        self.last_emitted = now

    def emit(self):
        with self.lock:
            self._emit(self.clock(), force=True)


class JournalIndex:
    def __init__(self, path, *, deferred_errors=()):
        self.path, self.offset, self.buffer = Path(path), 0, b""
        self.file_identity = None
        self.deferred_errors = deferred_errors
        self.complete, self.active, self.failed, self.deferred = set(), {}, set(), set()
        self.starts, self.durations, self.finished = {}, {}, {}

    def event(self, identifier, state, **details):
        if not identifier:
            return
        stamp = details.get("time", time.time())
        if state == "running":
            if identifier in self.complete:
                return
            # Transport retries retain their original start, including backoff.
            # A fresh attempt following a terminal failure gets a fresh clock.
            if identifier not in self.active:
                self.starts[identifier] = stamp
            self.failed.discard(identifier)
            self.deferred.discard(identifier)
            if identifier not in self.complete:
                self.active[identifier] = self.starts[identifier]
        if state in ("complete", "cached"):
            duplicate = identifier in self.complete
            self.complete.add(identifier)
            self.failed.discard(identifier)
            self.deferred.discard(identifier)
            if state == "complete" and not duplicate:
                self.durations[identifier] = max(0, stamp - self.starts.get(identifier, stamp))
                self.finished[identifier] = stamp
        if state in ("failed", "deferred"):
            if identifier in self.complete:
                return
            budget = state == "deferred" or any(message in details.get("error", "") for message in self.deferred_errors)
            self.failed.discard(identifier)
            self.deferred.discard(identifier)
            (self.deferred if budget else self.failed).add(identifier)
        if state in ("complete", "cached", "failed", "deferred"):
            self.active.pop(identifier, None)

    def refresh(self):
        if not self.path.exists():
            return
        info = self.path.stat()
        identity = info.st_dev, info.st_ino
        if info.st_size < self.offset or (self.file_identity is not None and identity != self.file_identity):
            # A replaced/truncated journal is replayed rather than concatenated
            # with a stale partial record from the earlier file.
            self.offset, self.buffer = 0, b""
            self.complete.clear()
            self.active.clear()
            self.failed.clear()
            self.deferred.clear()
            self.starts.clear()
            self.durations.clear()
            self.finished.clear()
        self.file_identity = identity
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            data = self.buffer + stream.read()
            self.offset = stream.tell()
        lines = data.split(b"\n")
        self.buffer = lines.pop()
        for line in lines:
            if not line:
                continue
            event = json.loads(line)
            identifier, legacy = event.pop("id", None), event.pop("task", None)
            if identifier is not None and legacy is not None and identifier != legacy:
                raise ValueError("journal record has conflicting id and task")
            identifier, state = identifier if identifier is not None else legacy, event.pop("state")
            self.event(identifier, state, **event)


def remaining_work(tasks, completed, active, predict, concurrency, *, now=None, overhead=1.15, residual=None):
    """List-schedule known remaining work; unknown tails are never zero ETA.

    Domain predictors provide total service costs. Optional empirical residuals
    condition on a task's elapsed age. The same worker aggregation serves all
    progress reporters; a final long job is not divided by idle worker slots.
    """
    validate_concurrency(concurrency)
    if not math.isfinite(overhead) or overhead <= 0:
        raise ValueError("positive concurrency and finite overhead required")
    now = time.time() if now is None else now
    unknown, overruns = 0, 0
    lanes: list[float] = []
    queued: list[float] = []
    ambiguous_starts = len(set(active) & (tasks.keys() - completed)) > concurrency
    for identifier, task in tasks.items():
        if identifier in completed:
            continue
        prediction = predict(task)
        if prediction is not None and (not math.isfinite(prediction) or prediction < 0):
            raise ValueError("predicted cost must be nonnegative and finite")
        running = identifier in active
        cost = prediction
        if running:
            elapsed = max(0., now - active[identifier])
            if ambiguous_starts:
                cost = None
            elif residual is not None:
                cost = residual(task, elapsed)
            else:
                cost = prediction - elapsed if prediction is not None and elapsed < prediction else None
            if cost is None and prediction is not None and elapsed >= prediction:
                overruns += 1
        if cost is None:
            unknown += 1
            if running and not ambiguous_starts:
                lanes.append(0.)
            continue
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("predicted residual must be nonnegative and finite")
        (lanes if running else queued).append(float(cost))
    lanes.extend([0.] * (concurrency - len(lanes)))
    heapq.heapify(lanes)
    for cost in queued:
        first = heapq.heappop(lanes)
        heapq.heappush(lanes, first + cost)
    known = max(lanes, default=0.) * overhead
    return dict(
        estimated_remaining_seconds=known if not unknown else None,
        known_remaining_seconds=known,
        unknown_cost_tasks=unknown,
        active_estimate_overruns=overruns,
    )
