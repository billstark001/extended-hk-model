"""Generate Figure 1 from the two fixed saved pathway simulations."""

from __future__ import annotations

import argparse
import shutil
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt

from common.io.json import atomic_json, fingerprint, sha
from common.io.references import portable_path, source_hashes
from common.plotting.files import save_figure
from common.storage.documents import DocumentStore, DocumentWrite
from ehk.analysis.statistics import analysis_protocol, source_identity
from ehk.domain import InputIdentity
from ehk.metrics.protocol import metric_protocol
from ehk.micro.activity import load_activity
from ehk.micro.simulation import SimulationAdapter
from experiments.paper.mechanisms.pathway_formation.baseline_data import (
    FOLLOWING_ITERATIONS,
    INITIAL_ITERATIONS,
    LAYOUT_SEED,
    LAYOUT_TIMES,
    load_case,
)
from experiments.paper.mechanisms.pathway_formation.figure1_design import SNAPSHOT_TIMES, figure1_tasks
from experiments.paper.mechanisms.pathway_formation.render_baseline import (
    FIGURE_HEIGHT,
    FIGURE_WIDTH,
    figure_caption,
    figure_style,
    render_with_protocol,
)
from experiments.paper.paths import PATHWAY_FORMATION_OUTPUT
from experiments.workspaces import workspace_dir

OUTPUT_STEM = "mech_map_baseline_cmp"


@contextmanager
def _staged_events(record, source: InputIdentity, scratch: Path):
    """Keep SQLite reader sidecars off the archived volume."""
    original = record.events_db_path
    database = Path(original)
    for suffix in ("-wal", "-journal"):
        sidecar = database.with_name(database.name + suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ValueError(f"staging requires a standalone events.db, found nonempty {sidecar}")
    expected = next((item.sha256 for item in source.files if item.path == "events.db"), None)
    if not expected:
        raise ValueError(f"missing source identity for {database}")
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="figure1-events-", dir=scratch) as temporary:
        staged = Path(temporary) / "events.db"
        shutil.copyfile(database, staged)
        if sha(staged) != expected:
            raise RuntimeError(f"event database changed during staging: {database}")
        record.events_db_path = str(staged)
        try:
            yield
        finally:
            record.events_db_path = original


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, help="Raw run root; defaults to the local_mech workspace.")
    parser.add_argument(
        "--output", type=Path, help="Figure directory; defaults to EHK_PATHWAY_FORMATION_OUTPUT_DIR/figures."
    )
    parser.add_argument(
        "--stage-events",
        action="store_true",
        help="Read each finished, standalone event database through a temporary copy beside the output.",
    )
    args = parser.parse_args(argv)
    root = args.workspace.expanduser().resolve() if args.workspace is not None else workspace_dir("local_mech")
    output = (
        args.output.expanduser().resolve()
        if args.output is not None
        else PATHWAY_FORMATION_OUTPUT.resolve() / "figures"
    )
    from smp_bindings import RawSimulationRecord

    if args.stage_events and (
        output.is_relative_to(root) or (output.parent / "derived").resolve().is_relative_to(root)
    ):
        raise ValueError("choose figure and derived output directories outside the archived workspace")
    tasks = figure1_tasks()
    # Plotting validates existing records without requiring a new simulation/storage receipt.
    adapter = SimulationAdapter(Path(), root)
    cases, sources, activities = [], [], []
    for task in tasks:
        adapter.validate_existing(task)
        record = RawSimulationRecord(str(root), task.metadata)
        if not record.is_finished or not record.is_sanitized:
            raise ValueError(f"missing or unfinished Figure 1 run: {root / task.id}; run figure1_design first")
        before = source_identity(root / task.id)
        staging = _staged_events(record, before, output.parent) if args.stage_events else nullcontext()
        with staging, record:
            case = load_case(record)
            activity = load_activity(record)
        if source_identity(root / task.id) != before:
            raise RuntimeError(f"raw inputs changed while drawing Figure 1: {task.id}")
        cases.append(case)
        activities.append(activity)
        sources.append(before)
    pair = (cases[0], cases[1])
    output.mkdir(parents=True, exist_ok=True)
    module = Path(__file__).resolve()
    repository = module.parents[4]
    implementation = source_hashes(
        [
            module,
            *[
                module.with_name(name)
                for name in ("baseline_data.py", "baseline_display.py", "render_baseline.py", "figure1_design.py")
            ],
            repository / "src/ehk/micro/activity.py",
            repository / "src/common/plotting/core.py",
            repository / "src/common/plotting/files.py",
        ],
        root=repository,
    )
    protocol = analysis_protocol()
    key = fingerprint(
        {"sources": [source.fingerprint for source in sources], "analysis": protocol, "figure": implementation}
    )
    database = output.parent / "derived" / "analysis.sqlite"
    sources = [replace(source, directory=portable_path(source.directory, base=database.parent)) for source in sources]
    case_keys = {case.name: fingerprint((key, case.name)) for case in pair}
    with DocumentStore(database) as store:
        store.put_many(
            [
                DocumentWrite(
                    "figure1.protocol",
                    key,
                    {"sources": sources, "analysis": protocol, "figure": implementation, "case_keys": case_keys},
                ),
                *[DocumentWrite("figure1.cases", case_keys[case.name], case) for case in pair],
                *[
                    DocumentWrite("figure1.activities", case_keys[case.name], activity)
                    for case, activity in zip(pair, activities)
                ],
            ]
        )
    figure, display_protocol = render_with_protocol(pair, (activities[0], activities[1]))
    try:
        with figure_style():
            save_figure(figure, output / f"{OUTPUT_STEM}.png", dpi=320)
            save_figure(figure, output / f"{OUTPUT_STEM}.pdf", dpi=400)
    finally:
        plt.close(figure)
    caption_path = output / f"{OUTPUT_STEM}_caption.tex"
    caption_path.write_text(figure_caption(pair))
    provenance = {
        "figure": "EHK Figure 1",
        "path_schema": 2,
        "database": portable_path(database, base=output),
        "analysis_key": key,
        "implementation_sha256": implementation,
        "metric_protocol": metric_protocol(),
        "layout": {
            "method": "force",
            "seed": LAYOUT_SEED,
            "initial_iterations": INITIAL_ITERATIONS,
            "following_iterations": FOLLOWING_ITERATIONS,
            "chronology": LAYOUT_TIMES,
            "sorted_nodes_edges": True,
            "orientation": "per-state gravity equilibrium with weights 1-x about positional centroid",
            "size_alignment": "isotropic, common vertical extent",
            "display": display_protocol,
        },
        "snapshot_times": SNAPSHOT_TIMES,
        "normalized_time": "t_n=t/t_a; floor(t_n*t_a) selects the saved state",
        "activity": "first sampled I_s crossing max(.98*I_s(T),.75), interpolated to integer t_a by calc_active_step",
        "panels": {
            "a": "PbS networks",
            "b": "SbP networks",
            "c": "PbS activities",
            "d": "SbP activities",
            "e": "PbS indices",
            "f": "SbP indices",
            "g": "phase",
        },
        "size_inches": [FIGURE_WIDTH, FIGURE_HEIGHT],
        "network": "all nodes and directed ties; arrowheads omitted",
        "versions": {package: version(package) for package in ("numpy", "scipy", "networkx", "matplotlib")},
        "cases": [
            {
                "metadata": case.metadata,
                "source": source,
                "document_key": case_keys[case.name],
                "t_a": case.active_step,
                "T": case.terminal_step,
                "I_w": case.pathway_index,
                "snapshot_steps": [snap.step for snap in case.snapshots],
            }
            for case, source in zip(pair, sources)
        ],
        "outputs": {
            path.name: sha(path)
            for path in [output / f"{OUTPUT_STEM}.png", output / f"{OUTPUT_STEM}.pdf", caption_path]
        },
    }
    atomic_json(output / "provenance.json", provenance)
    print(output / f"{OUTPUT_STEM}.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
