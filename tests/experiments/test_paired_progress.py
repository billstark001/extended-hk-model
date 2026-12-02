"""Paired studies retain cached coverage and own the correctly configured heartbeat."""

from types import SimpleNamespace

import pytest

from ehk.domain import Binding
from ehk.micro import paired
from tests.experiments import recommendation_fixtures as fixtures


@pytest.mark.parametrize("fail", [False, True])
def test_paired_entry_owns_ordered_parallel_progress_and_closes_it(tmp_path, monkeypatch, fail):
    full = fixtures.plan("recommender_variants")
    plan = fixtures.plan("recommender_variants", tasks=full.tasks[:4])
    binary = tmp_path / "smp"
    binary.write_bytes(b"not executed")
    observed = []

    class Store:
        def __init__(self, directory):
            pass

        def get_task(self, task, plan):
            return SimpleNamespace(result=None) if task.id == plan.tasks[0].id else None

        def close(self):
            pass

    def execute(tasks, adapter, *, concurrency, progress, journal, **kwargs):
        observed.append(progress)
        assert concurrency == progress.concurrency == 12
        assert progress.order == [task.id for task in plan.tasks]
        assert progress.snapshot()["cached"] == 1
        assert progress.snapshot()["done"] == progress.snapshot()["reused"] == 1
        assert progress.snapshot()["total"] == 4 and progress.snapshot()["remaining"] == 3
        assert progress.thread.is_alive()
        if fail:
            raise RuntimeError("fixture interruption")
        for task in tasks:
            journal.event(task.id, "running")
            progress.event(task.id, "running")
            journal.event(task.id, "complete")
            progress.event(task.id, "complete")

    monkeypatch.setattr(paired, "StudyStore", Store)
    monkeypatch.setattr(paired, "execute_tasks", execute)
    options = dict(plan_factory=lambda: plan,
                   binding_factory=lambda *args: Binding(binary_sha256="fixture"),
                   task_runner=lambda *args: pytest.fail("native task must not run"),
                   result_arms=lambda result: ())
    if fail:
        with pytest.raises(RuntimeError, match="fixture interruption"):
            paired.run_dataset(tmp_path / "study", binary, 12, **options)
    else:
        assert paired.run_dataset(tmp_path / "study", binary, 12, **options).completed == 4
    assert len(observed) == 1 and observed[0].thread is None
