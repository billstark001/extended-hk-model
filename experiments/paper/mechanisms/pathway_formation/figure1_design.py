"""Fixed reproducible simulation design for the main pathway-identification figure."""

from __future__ import annotations

from common.runtime.concurrency import parse_concurrency, validate_concurrency

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from common.experiments.execution import execute_tasks
from common.experiments.lifecycle import RunStatus, TaskJournal, Workflow, interruptible, session_lock
from common.experiments.plans import freeze_manifest, freeze_plan
from common.io.json import canonical
from ehk.domain import Coordinates, HKParams, RecommenderParams, Rng, ScenarioMetadata, Task, TrajectoryPrecision
from ehk.micro.simulation import SimulationAdapter
from ehk.micro.original import execution_provenance
from experiments.paths import SMP_BINARY

SNAPSHOT_TIMES = (0.1, 0.25, 0.5, 1.0)


@dataclass(frozen=True, slots=True)
class Figure1Case:
    key: str
    label: str
    name: str
    influence: float
    seed1: str
    seed2: str

    def metadata(self) -> ScenarioMetadata:
        """Return fresh complete metadata, independent of the legacy mechanism cases."""
        return ScenarioMetadata(
            UniqueName=self.name,
            HKParams=HKParams(Tolerance=0.45, Influence=self.influence, RewiringRate=0.025, RepostRate=0.1),
            DynamicsType="HK",
            DataVersion=2,
            RNG=Rng(Algorithm="pcg64-dxsm-v1", Seed1=self.seed1, Seed2=self.seed2),
            RecsysFactoryType="Random",
            RecsysCount=10,
            PostRetainCount=3,
            MaxSimulationStep=20_000,
            NetworkType="Random",
            NodeCount=500,
            NodeFollowCount=15,
            RecSysParams=RecommenderParams(
                NoiseStd=0.1,
                OpRandomNoiseStd=2.0,
                UseCache=True,
                Tolerance=0.4,
                Steepness=1.0,
                RandomRatio=0.0,
                MixRate=0.1,
                LogRecommendations=False,
            ),
            TrajectoryPrecision=TrajectoryPrecision(opinions="float64", opinion_sums="float64"),
            AgentNumber=True,
            OpinionSum=True,
            RewiringEvent=True,
            PostEvent=True,
            ViewPostsEvent=False,
            ViewPostsDetails=False,
        )


# These roots were verified with duplicate complete runs. They were originally
# derived from the recalculation-v1 baseline_pbs/baseline_sbp identities; only
# the run names and repost rate changed for the Figure 1 examples.
FIGURE1_CASES = (
    Figure1Case("pbs", "PbS", "s_mech_pbs_repost_p01", 0.05, "0xb0a1dca8c417de98", "0xcfe54037c77db20c"),
    Figure1Case("sbp", "SbP", "s_mech_sbp_repost_p01", 0.005, "0x8ba9afdaf5af1ff8", "0xf736b76584551492"),
)


def figure1_tasks() -> tuple[Task, ...]:
    return tuple(
        Task(
            id=case.name,
            metadata=case.metadata(),
            coordinates=Coordinates(
                case=case.key,
                influence=case.influence,
                rewiring=0.025,
                repost=0.1,
                recommendation="Random",
                tolerance=0.45,
            ),
        )
        for case in FIGURE1_CASES
    )


def run_figure1(run_dir: Path, binary: Path, *, concurrency: int = 2) -> RunStatus:
    """Run or resume only the two fixed examples through the shared SMP runner."""
    validate_concurrency(concurrency)
    run_dir, binary = Path(run_dir).expanduser().resolve(), Path(binary).expanduser().resolve()
    tasks = figure1_tasks()
    adapter = SimulationAdapter(binary, run_dir)
    control = run_dir / ".paper-runtime" / "figure1"

    with session_lock(control), interruptible():
        for task in tasks:
            adapter.validate_existing(task)

        def freeze():
            plan = freeze_plan(
                control / "plan.json",
                json.loads(
                    canonical({"schema": 1, "study": "paper_figure1", "snapshot_times": SNAPSHOT_TIMES, "tasks": tasks})
                ),
            )
            freeze_manifest(control / "binding.json", execution_provenance(binary))
            return plan

        workflow = Workflow({"plan": freeze}, control / "attempt.json", profile="figure1", concurrency=concurrency)
        workflow.dispatch("plan")
        journal = TaskJournal(control)

        def execute():
            state = "complete"
            try:
                execute_tasks(tasks, adapter, concurrency=concurrency, journal=journal, raise_failures=False)
            except BaseException as error:
                state = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
                raise
            finally:
                result = journal.finish((task.id for task in tasks), state)
            return result

        workflow.stages["run"] = execute
        return workflow.dispatch("run")


def main(argv=None) -> RunStatus:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Raw root containing the two scenario directories.")
    parser.add_argument(
        "--smp-binary", type=Path, help="Persistent SMP executable (default: configured SMP_BINARY_PATH)."
    )
    parser.add_argument("--concurrency", type=parse_concurrency, default=2)
    args = parser.parse_args(argv)
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    return run_figure1(args.run_dir, args.smp_binary or SMP_BINARY.resolve(), concurrency=args.concurrency)


if __name__ == "__main__":
    outcome = main()
    if outcome.state != "complete":
        raise SystemExit(1)
