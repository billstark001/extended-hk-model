"""Execute a caller-supplied microscopic design through the shared experiment lifecycle.

Scientific task generation belongs to the caller; this adapter never imports experiments.
"""

import platform
import subprocess
from pathlib import Path

from common.experiments.execution import execute_tasks
from common.experiments.lifecycle import TaskJournal, Workflow, interruptible, session_lock
from common.experiments.plans import freeze_manifest
from common.io.json import fingerprint, sha
from common.runtime.concurrency import validate_concurrency
from common.runtime.git import git_fingerprint
from ehk.analysis.models import AnalysisOutcome
from ehk.domain import Binding, GitProvenance, Plan, freeze_plan
from ehk.micro.simulation import SimulationAdapter


def execution_provenance(binary, *, source_root=None):
    """Bind the executable and actual Python working tree, including new modules."""
    binary = Path(binary).resolve()
    root = Path(source_root).resolve() if source_root is not None else Path(__file__).resolve().parents[3]
    sources = {
        path.relative_to(root).as_posix(): sha(path)
        for directory in (root / "src", root / "experiments")
        for path in sorted(directory.rglob("*.py"))
        if not any(part.startswith("._") or part in ("__pycache__", "__MACOSX", ".DS_Store")
                   for part in path.relative_to(root).parts)
    }
    build = subprocess.run(["go", "version", "-m", str(binary)], text=True, capture_output=True, check=False)
    return Binding(binary_sha256=sha(binary), binary_build_info=build.stdout.strip(),
                   python_version=platform.python_version(), python_source_sha256=sources,
                   python_git=GitProvenance(**git_fingerprint(root)))


def freeze_study(plan: Plan, workspace, binary, *, provenance=None):
    workspace = Path(workspace).resolve()
    control = workspace / ".paper-runtime" / plan.profile
    plan = freeze_plan(control / "plan.json", plan)
    freeze_manifest(control / "binding.json", (provenance or execution_provenance)(binary))
    return plan


def run_simulations(plan: Plan, workspace, binary, concurrency=4, *, provenance=None):
    validate_concurrency(concurrency)
    workspace, binary = Path(workspace).resolve(), Path(binary).resolve()
    tasks = plan.tasks
    adapter = SimulationAdapter(binary, workspace)
    for task in tasks:
        adapter.validate_existing(task)
    control = workspace / ".paper-runtime" / plan.profile
    with session_lock(control), interruptible():
        workflow = Workflow(
            {"plan": lambda: freeze_study(plan, workspace, binary, provenance=provenance)},
            control / "attempt.json",
        )
        workflow.dispatch("plan")
        workspace.mkdir(parents=True, exist_ok=True)
        journal = TaskJournal(control)

        def execute():
            state = "complete"
            try:
                execute_tasks(tasks, adapter, concurrency=concurrency, journal=journal, raise_failures=False)
            except BaseException as error:
                state = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
                raise
            finally:
                result = AnalysisOutcome.from_journal(journal.finish((task.id for task in tasks), state),
                                                     fingerprint(plan),
                                                     str(workspace))
            return result

        workflow.stages["run"] = execute
        return workflow.dispatch("run")
