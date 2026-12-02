"""Deterministic costs, queue composition, censoring and progress lifecycle."""
import io
import heapq
import json
from unittest.mock import Mock

import pytest

from common.experiments.execution import TaskAdapter, execute_tasks
from common.experiments.progress import JournalIndex, Progress, remaining_work


class Clock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def meter(total, **kwargs):
    clock = Clock()
    return Progress(total, clock=clock, stream=io.StringIO(), **kwargs), clock


def finish(progress, clock, identifier, seconds, state="complete"):
    progress.event(identifier, "running")
    clock.advance(seconds)
    progress.event(identifier, state)


def test_three_stable_cycles_forecast_fast_slow_combinations_in_planned_order():
    progress, clock = meter(16, identifiers=[str(i) for i in range(16)])
    for index, cost in enumerate([1., 1., 1., 20.] * 3):
        finish(progress, clock, str(index), cost)
        if index == 7:
            assert progress.snapshot()["periodic_tasks"] is None
    snapshot = progress.snapshot()
    assert snapshot["periodic_tasks"] == 4
    assert snapshot["estimated_remaining_seconds"] == pytest.approx(23.)


def test_cycle_detection_uses_service_position_not_concurrent_finish_order():
    progress, clock = meter(16, identifiers=[str(i) for i in range(16)], concurrency=4)
    # Model a real four-worker queue: later fast services finish while an
    # earlier slow service still runs. The clock only advances.
    costs, events, finished = [1., 1., 1., 20.] * 3, [], []
    next_job = iter(range(len(costs)))
    def start(index):
        progress.event(str(index), "running")
        heapq.heappush(events, (clock.now + costs[index], index))
    for _ in range(4):
        start(next(next_job))
    while events:
        clock.now, index = heapq.heappop(events)
        progress.event(str(index), "complete")
        finished.append(index)
        following = next(next_job, None)
        if following is not None:
            start(following)
    assert finished.index(4) < finished.index(3)
    assert progress.snapshot()["periodic_tasks"] == 4


def test_cycle_can_cover_twelve_fast_then_thirty_six_slow_jobs():
    progress, clock = meter(192, identifiers=[str(i) for i in range(192)])
    costs = [1.] * 12 + [20.] * 36
    for index, cost in enumerate(costs * 3):
        finish(progress, clock, str(index), cost)
    snapshot = progress.snapshot()
    assert snapshot["periodic_tasks"] == 48
    assert snapshot["estimated_remaining_seconds"] == pytest.approx(sum(costs))


def test_sustained_regime_change_adapts_without_discarding_rare_slow_jobs():
    progress, clock = meter(26)
    for index, cost in enumerate([1.] * 16 + [10.] * 8):
        finish(progress, clock, str(index), cost)
    assert progress.snapshot()["estimated_remaining_seconds"] == pytest.approx(20.)
    rare, timer = meter(102)
    for index, cost in enumerate([100.] + [1.] * 100):
        finish(rare, timer, str(index), cost)
    assert rare.snapshot()["estimated_remaining_seconds"] > 1.


def test_unseen_declared_cost_group_stays_unknown_and_known_groups_use_queue_mix():
    identifiers = ["fast1", "slow1", "fast2", "fast3", "fast4", "slow2"]
    progress, clock = meter(6, identifiers=identifiers,
                            groups={key: key[:4] for key in identifiers})
    finish(progress, clock, "fast1", 1.)
    assert progress.snapshot()["estimated_remaining_seconds"] is None
    assert progress.snapshot()["unknown_cost_tasks"] == 2
    finish(progress, clock, "slow1", 10.)
    # The two sparse group means shrink toward the global 5.5-second prior:
    # three fast jobs at 4 seconds and one slow job at 7 seconds remain.
    assert progress.snapshot()["estimated_remaining_seconds"] == pytest.approx(19.)


def test_one_late_unseen_group_does_not_block_a_warmed_576_task_forecast():
    identifiers = [str(index) for index in range(576)]
    groups = {identifier: ("measured", 0., "OpinionM9") for identifier in identifiers}
    groups["412"] = ("unavailable", "missing_primary")
    progress, clock = meter(576, identifiers=identifiers, groups=groups, min_interval=1)
    assert progress.snapshot()["estimated_remaining_seconds"] is None
    for index in range(3):
        finish(progress, clock, str(index), 1.)
        assert progress.snapshot()["estimated_remaining_seconds"] is None
    finish(progress, clock, "3", 1.)
    value = progress.snapshot()
    assert value["estimated_remaining_seconds"] == pytest.approx(572.)
    assert value["imputed_cost_tasks"] == 1 and value["unknown_cost_tasks"] == 0
    assert "imputed from prior" in value["estimate_quality"]


def test_nearest_tuple_parent_is_preferred_to_an_unrelated_global_prior():
    identifiers = [f"measured-{i}" for i in range(4)] + [f"other-{i}" for i in range(4)] + ["new-policy"]
    groups = {identifier: ("measured", 0., "OpinionM9") if identifier.startswith("measured")
              else ("other", "unrelated") for identifier in identifiers}
    groups["new-policy"] = ("measured", 0., "StructureM9")
    progress, clock = meter(9, identifiers=identifiers, groups=groups)
    for identifier in identifiers[:-1]:
        finish(progress, clock, identifier, 10. if identifier.startswith("measured") else 100.)
    snapshot = progress.snapshot()
    assert snapshot["estimated_remaining_seconds"] == pytest.approx(10.)
    assert snapshot["imputed_cost_tasks"] == 1


def test_a_group_evicted_from_bounded_history_can_use_the_current_prior():
    identifiers = [str(index) for index in range(261)]
    groups = {identifier: "new" for identifier in identifiers}
    groups.update({identifier: "old" for identifier in [*identifiers[:4], identifiers[-1]]})
    progress, clock = meter(261, identifiers=identifiers, groups=groups, min_interval=1)
    for index in range(260):
        finish(progress, clock, str(index), 2. if index < 4 else 1.)
    snapshot = progress.snapshot()
    assert snapshot["successful_samples"] == 256
    assert snapshot["estimated_remaining_seconds"] == pytest.approx(1.)
    assert snapshot["imputed_cost_tasks"] == 1


def test_cache_failure_and_deferred_time_cannot_bootstrap_an_unknown_group():
    identifiers = ["cache", "fail", "later", "a", "b", "c", "d", "unseen"]
    groups = {identifier: "known" for identifier in identifiers}
    groups["unseen"] = "unseen"
    progress, clock = meter(8, identifiers=identifiers, groups=groups)
    for identifier, state in (("cache", "cached"), ("fail", "failed"), ("later", "deferred")):
        finish(progress, clock, identifier, 100., state)
    for identifier in "abc":
        finish(progress, clock, identifier, 1.)
    assert progress.snapshot()["estimated_remaining_seconds"] is None
    finish(progress, clock, "d", 1.)
    snapshot = progress.snapshot()
    assert snapshot["successful_samples"] == 4
    assert snapshot["estimated_remaining_seconds"] == pytest.approx(1.)


def test_active_long_tail_stays_pending_instead_of_becoming_zero():
    progress, clock = meter(2, identifiers=["fast", "slow"], concurrency=2)
    finish(progress, clock, "fast", 1.)
    progress.event("slow", "running")
    clock.advance(5.)
    before = progress.snapshot()
    assert before["done"] == 1 and before["active"] == 1
    assert before["estimated_remaining_seconds"] is None
    assert before["active_estimate_overruns"] == 1
    progress.emit()
    assert progress.snapshot()["done"] == 1


def test_active_remaining_time_conditions_on_surviving_elapsed_age():
    progress, clock = meter(3, identifiers=["a", "b", "active"], concurrency=4)
    finish(progress, clock, "a", 1.)
    finish(progress, clock, "b", 10.)
    progress.event("active", "running")
    clock.advance(4.)
    assert progress.snapshot()["estimated_remaining_seconds"] == pytest.approx(6.)


def test_active_task_can_borrow_a_supported_parent_tail_after_warmup():
    identifiers = ["a", "b", "c", "d", "active"]
    groups = {identifier: ("measured", 0., "OpinionM9") for identifier in identifiers}
    groups["active"] = ("measured", 0., "StructureM9")
    progress, clock = meter(5, identifiers=identifiers, groups=groups)
    for identifier, cost in zip("abcd", (1., 1., 1., 10.)):
        finish(progress, clock, identifier, cost)
    progress.event("active", "running")
    clock.advance(4.)
    snapshot = progress.snapshot()
    assert snapshot["estimated_remaining_seconds"] == pytest.approx(6.)
    assert snapshot["borrowed_active_tail_tasks"] == 1
    assert snapshot["extrapolated_active_tasks"] == 0


def test_supported_history_gives_a_labelled_age_adaptive_overrun_heuristic():
    progress, clock = meter(5, identifiers=["a", "b", "c", "d", "active"])
    for identifier in "abcd":
        finish(progress, clock, identifier, 1.)
    progress.event("active", "running")
    clock.advance(10.)
    first = progress.snapshot()
    assert first["estimated_remaining_seconds"] == pytest.approx(2.5)
    assert first["extrapolated_active_tasks"] == 1 and first["active_estimate_overruns"] == 1
    assert "extrapolated (rough)" in first["estimate_quality"]
    clock.advance(10.)
    progress.emit()
    second = progress.snapshot()
    assert second["estimated_remaining_seconds"] == pytest.approx(5.)
    assert second["successful_samples"] == 4 and second["done"] == 4


def test_warmed_progress_fallback_does_not_relax_strict_external_domain_predictions():
    unknown = remaining_work(dict(a="unknown"), set(), {}, lambda task: None, 2, now=0.)
    overrun = remaining_work(dict(a=1.), set(), dict(a=0.), lambda task: task, 2, now=10.)
    assert unknown["estimated_remaining_seconds"] is None
    assert overrun["estimated_remaining_seconds"] is None


def test_cache_failed_deferred_and_duplicate_completions_do_not_train_costs():
    progress, clock = meter(5)
    for identifier, state in (("cache", "cached"), ("failure", "failed"), ("later", "deferred")):
        finish(progress, clock, identifier, 100., state)
    assert progress.snapshot()["successful_samples"] == 0
    assert progress.snapshot()["estimated_remaining_seconds"] is None
    finish(progress, clock, "real", 2.)
    clock.advance(100.)
    progress.event("real", "complete")
    value = progress.snapshot()
    assert value["successful_samples"] == 1
    assert value["done"] == 4
    assert (value["cached"], value["failed"], value["deferred"]) == (1, 1, 1)
    assert value["estimated_remaining_seconds"] == pytest.approx(2.)


@pytest.mark.parametrize("state", ["cached", "complete"])
def test_resumed_progress_separates_reused_results_from_this_run(state):
    identifiers = [str(index) for index in range(496)]
    progress, clock = meter(496, identifiers=identifiers, concurrency=12, min_interval=1)
    clock.advance(70.)  # Time spent validating results from an earlier run.
    for identifier in identifiers[:220]:
        progress.event(identifier, state)
    assert progress.snapshot()["successful_samples"] == 0
    assert progress.snapshot()["estimated_remaining_seconds"] is None
    for identifier in identifiers[220:224]:
        finish(progress, clock, identifier, 180.)
    snapshot = progress.snapshot()
    assert (snapshot["done"], snapshot["total"]) == (224, 496)
    assert snapshot["reused"] == 220
    assert snapshot["remaining"] == 272 and snapshot["successful_samples"] == 4
    assert snapshot["estimated_remaining_seconds"] == pytest.approx(23 * 180.)
    progress.emit()
    line = progress.stream.getvalue().splitlines()[-1]
    assert "[224/496]" in line and "reused 220" in line and "remaining 272" in line


@pytest.mark.parametrize("batch", [False, True])
def test_all_reused_results_have_no_run_work_or_eta(batch):
    progress, _ = meter(2, identifiers=["cached", "earlier-completion"], batch=batch)
    progress.event("cached", "cached")
    progress.event("earlier-completion", "complete")
    progress.event("cached", "running")  # Late or duplicate events cannot reintroduce work.
    snapshot = progress.snapshot()
    assert snapshot["done"] == snapshot["total"] == snapshot["reused"] == 2
    assert snapshot["remaining"] == 0
    assert snapshot["active"] == snapshot["successful_samples"] == snapshot["estimated_remaining_seconds"] == 0
    assert "[2/2]" in progress.stream.getvalue().splitlines()[-1]


@pytest.mark.parametrize("stream", [False, True])
def test_thread_service_cost_excludes_cache_validation_and_reused_tasks(monkeypatch, stream):
    import common.experiments.execution as execution

    progress, clock = meter(3, identifiers=["cached", "a", "b"])
    snapshots = []
    states = []

    def schedule(function, tasks, concurrency, *, event, **kwargs):
        for task in tasks:
            event(task, "running", attempt=1)
            function(task)
            event(task, "complete", attempt=1)
            snapshots.append(progress.snapshot())

    def cached(task):
        assert progress.snapshot()["active"] == 0
        clock.advance(100.)
        return task == "cached"

    def compute(task):
        assert progress.snapshot()["active"] == 1
        clock.advance(2.)
        return task

    def save(task, result):
        clock.advance(1.)  # Successful persistence remains part of service time.

    monkeypatch.setattr(execution, "run_tasks", schedule)
    journal = Mock()
    journal.event.side_effect = lambda identifier, state, **details: states.append((identifier, state))
    execute_tasks(iter(["cached", "a", "b"]), TaskAdapter(str, cached, compute, save),
                  progress=progress, journal=journal, stream=stream)
    assert snapshots[0]["successful_samples"] == 0
    assert snapshots[1]["estimated_remaining_seconds"] == pytest.approx(3.)
    assert snapshots[1]["successful_samples"] == 1
    assert snapshots[2]["estimated_remaining_seconds"] == 0
    assert [sample[3] for sample in progress.costs.samples] == [3., 3.]
    assert states == [("cached", "running"), ("cached", "cached"),
                      ("a", "running"), ("a", "complete"), ("b", "running"), ("b", "complete")]


def test_transport_retry_keeps_the_original_start_including_backoff():
    progress, clock = meter(2)
    progress.event("a", "running")
    clock.advance(1)
    progress.event("a", "retrying")
    clock.advance(4)
    progress.event("a", "running")
    clock.advance(2)
    progress.event("a", "complete")
    assert progress.snapshot()["estimated_remaining_seconds"] == pytest.approx(7.)


def test_thread_transport_retry_keeps_service_age_after_initial_cache_validation(monkeypatch):
    import common.experiments.execution as execution

    progress, clock = meter(2, identifiers=["a", "next"])

    def schedule(function, tasks, concurrency, *, event, **kwargs):
        event("a", "running", attempt=1)
        with pytest.raises(TimeoutError):
            function("a")
        event("a", "retrying", attempt=1)
        clock.advance(4.)
        event("a", "running", attempt=2)
        function("a")

    calls = []

    def cached(task):
        clock.advance(100. if not calls else 1.)
        return False

    def compute(task):
        calls.append(task)
        clock.advance(2.)
        if len(calls) == 1:
            raise TimeoutError("transport fixture")
        return task

    monkeypatch.setattr(execution, "run_tasks", schedule)
    execute_tasks(["a"], TaskAdapter(str, cached, compute, lambda task, result: None), progress=progress)
    # Initial validation is excluded; retries retain elapsed service, backoff,
    # revalidation and the successful retry rather than resetting the start.
    assert progress.snapshot()["estimated_remaining_seconds"] == pytest.approx(9.)
    assert progress.snapshot()["successful_samples"] == 1


def test_batch_queued_spans_are_not_service_samples_and_stall_is_pending():
    progress, clock = meter(4, identifiers=list("abcd"), concurrency=2, batch=True)
    for identifier in "abcd":
        progress.event(identifier, "running")
    clock.advance(1)
    progress.event("a", "complete")
    assert progress.snapshot()["estimated_remaining_seconds"] is None
    progress.event("b", "complete")
    assert progress.snapshot()["estimated_remaining_seconds"] == pytest.approx(1.)
    clock.advance(5)
    snapshot = progress.snapshot()
    assert snapshot["successful_samples"] == 0
    assert snapshot["active"] == 2
    assert snapshot["estimated_remaining_seconds"] is None
    assert snapshot["active_estimate_overruns"] == 1


def test_warmed_batch_stall_uses_a_marked_rough_estimate_instead_of_permanent_pending():
    progress, clock = meter(8, identifiers=list("abcdefgh"), concurrency=2, batch=True)
    for identifier in "abcdefgh":
        progress.event(identifier, "running")
    for identifiers in ("ab", "cd"):
        clock.advance(1.)
        for identifier in identifiers:
            progress.event(identifier, "complete")
    clock.advance(8.)
    first = progress.snapshot()
    assert first["estimated_remaining_seconds"] == pytest.approx(2.)
    assert first["extrapolated_active_tasks"] == 1
    assert first["unknown_cost_tasks"] == 0
    clock.advance(8.)
    second = progress.snapshot()
    assert second["estimated_remaining_seconds"] == pytest.approx(4.)
    assert second["successful_samples"] == 0 and second["completed"] == 4


def test_heartbeat_never_advances_work_and_context_stops_on_exception():
    progress, clock = meter(1)
    calls = []
    class Stop:
        def wait(self, interval):
            calls.append(interval)
            return len(calls) == 2
    progress.stop_event = Stop()
    progress._heartbeat()
    assert len(calls) == 2 and progress.snapshot()["done"] == 0
    actual, _ = meter(1, interval=60)
    with pytest.raises(RuntimeError, match="stop"):
        with actual:
            thread = actual.thread
            assert thread.is_alive()
            raise RuntimeError("stop")
    assert actual.thread is None and not thread.is_alive()


@pytest.mark.parametrize("error", [BrokenPipeError("closed pipe"), OSError("volume lost"), ValueError("closed stream")])
def test_reporting_io_failure_does_not_replace_scientific_errors_or_commits(error):
    stream = Mock()
    stream.write.side_effect = error
    progress = Progress(1, stream=stream, interval=60)
    with pytest.raises(RuntimeError, match="scientific failure"):
        with progress:
            progress.event("a", "running")
            progress.event("a", "complete")
            assert progress.snapshot()["completed"] == 1
            raise RuntimeError("scientific failure")
    assert progress.thread is None
    assert progress.snapshot()["reporting_error"]


def test_snapshot_reuses_global_cost_prediction_for_large_queues(monkeypatch):
    progress, clock = meter(10_000)
    finish(progress, clock, "first", 1.)
    original = progress.costs.estimate
    calls = []
    def predict(task, cycle):
        calls.append(task)
        return original(task, cycle)
    monkeypatch.setattr(progress.costs, "estimate", predict)
    assert progress.snapshot()["estimated_remaining_seconds"] == pytest.approx(9999.)
    assert len(calls) == 1


def test_high_frequency_events_are_throttled_but_terminal_and_failures_are_visible():
    progress, clock = meter(100, min_interval=1)
    for index in range(100):
        finish(progress, clock, str(index), 0.)
    lines = progress.stream.getvalue().splitlines()
    assert len(lines) == 2
    assert "[100/100]" in lines[-1]
    assert Progress(0, stream=io.StringIO()).snapshot()["estimated_remaining_seconds"] == 0


def test_worker_schedule_preserves_indivisible_jobs_and_long_active_tail():
    tasks = {str(index): 10 for index in range(21)}
    assert remaining_work(tasks, set(), {}, lambda value: value, 6, now=0)["estimated_remaining_seconds"] == pytest.approx(46.)
    value = remaining_work(dict(long=200, next=1), set(), dict(long=0), lambda value: value, 4, now=100)
    assert value["estimated_remaining_seconds"] == pytest.approx(115.)
    late = remaining_work(dict(long=10), set(), dict(long=0), lambda value: value, 4, now=20)
    assert late["estimated_remaining_seconds"] is None and late["active_estimate_overruns"] == 1


def test_ambiguous_batch_starts_are_not_treated_as_real_concurrency():
    value = remaining_work(dict(a=10, b=10, c=10), set(), dict(a=0, b=0, c=0), lambda value: value, 2, now=1)
    assert value["estimated_remaining_seconds"] is None and value["unknown_cost_tasks"] == 3


def test_default_progress_is_stderr_and_custom_sinks_remain_two_argument(monkeypatch, capsys):
    adapter = TaskAdapter(str, lambda task: False, lambda task: task, lambda task, result: None)
    execute_tasks([1], adapter)
    output = capsys.readouterr()
    assert "[1/1]" in output.err and output.out == ""
    class Sink:
        def __enter__(self):
            raise AssertionError("custom lifecycle must remain caller-owned")
        def event(self, identifier, state):
            seen.append((identifier, state))
    seen = []
    execute_tasks([1], adapter, progress=Sink())
    assert ("1", "complete") in seen


def test_execution_cost_groups_are_forwarded_without_task_mutation(monkeypatch):
    import common.experiments.execution as execution
    observed = []
    class Spy(Progress):
        def __enter__(self):
            observed.append((self.order, self.groups, self.concurrency))
            return self
        def __exit__(self, *args):
            pass
    monkeypatch.setattr(execution, "Progress", Spy)
    tasks = [dict(id="a", kind="fast"), dict(id="b", kind="slow")]
    adapter = TaskAdapter(lambda task: task["id"], lambda task: True, lambda task: None,
                          lambda task, result: None, cost_group=lambda task: task["kind"])
    execute_tasks(tasks, adapter, concurrency=3)
    assert observed == [(["a", "b"], {"a": "fast", "b": "slow"}, 3)]


def test_custom_progress_uses_actual_parallel_capacity_before_forecasting(monkeypatch):
    import common.experiments.execution as execution

    progress, clock = meter(16)
    snapshots = []

    def schedule(function, tasks, concurrency, *, event, **kwargs):
        tasks = list(tasks)
        assert concurrency == 12 and progress.concurrency == 12
        for task in tasks[:12]:
            event(task, "running")
            # Simulate workers that have passed cache validation and entered
            # service; scheduler admission alone no longer starts the meter.
            progress.event(str(task), "running")
        for task in tasks[:4]:
            clock.advance(1)
            function(task)
        snapshots.append(progress.snapshot())
        for task in tasks[4:]:
            event(task, "running")
            clock.advance(1)
            function(task)

    monkeypatch.setattr(execution, "run_tasks", schedule)
    adapter = TaskAdapter(str, lambda task: False, lambda task: task, lambda task, result: None)
    execute_tasks(range(16), adapter, concurrency=12, progress=progress)
    assert snapshots[0]["active"] == 8
    assert snapshots[0]["successful_samples"] == 4
    assert snapshots[0]["unknown_cost_tasks"] == 0
    assert snapshots[0]["estimated_remaining_seconds"] > 0
    assert progress.thread is None  # A supplied monitor's lifetime remains caller-owned.


def test_journal_reads_id_or_legacy_task_and_handles_partial_or_truncated_files(tmp_path):
    path = tmp_path / "events.jsonl"
    first = json.dumps(dict(id="a", state="running", time=1))
    path.write_text(first[:12])
    index = JournalIndex(path)
    index.refresh()
    assert not index.active
    with path.open("a") as stream:
        stream.write(first[12:] + "\n")
        stream.write(json.dumps(dict(task="a", state="complete", time=4, unused="x" * 100)) + "\n")
    index.refresh()
    assert index.complete == {"a"} and index.durations == {"a": 3}
    path.write_text(json.dumps(dict(id="b", state="running", time=5)) + "\n")
    index.refresh()
    assert not index.complete and index.active == {"b": 5}
    with path.open("a") as stream:
        stream.write(json.dumps(dict(id="c", task="different", state="running")) + "\n")
    with pytest.raises(ValueError, match="conflicting"):
        index.refresh()


def test_journal_retry_terminal_states_and_history_are_consistent():
    index = JournalIndex("not-read")
    index.event("a", "running", time=1)
    index.event("a", "running", time=4)
    index.event("a", "complete", time=10)
    index.event("a", "complete", time=100)
    index.event("a", "cached", time=200)
    assert index.durations["a"] == 9 and index.finished["a"] == 10
    index.event("b", "running", time=1)
    index.event("b", "failed", time=2)
    index.event("b", "running", time=3)
    assert not index.failed and index.active["b"] == 3
    index.event("b", "deferred", time=4)
    assert index.deferred == {"b"} and not index.failed and not index.active


@pytest.mark.parametrize("kwargs", [dict(total=-1), dict(total=1, concurrency=0), dict(total=1, interval=0),
                                     dict(total=1, concurrency=1.5), dict(total=1, interval=float("nan")),
                                     dict(total=1, interval=float("inf")), dict(total=1, min_interval=float("nan")),
                                     dict(total=1, min_interval=float("inf")),
                                     dict(total=1, min_interval=-1), dict(total=2, identifiers=["a", "a"])])
def test_invalid_progress_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        Progress(**kwargs)
