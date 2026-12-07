"""Strictly read-only access to legacy main-scan records.

This module never simulates, migrates, backfills or writes a source sidecar.
Legacy float32 opinion channels are streamed from LZ4; optional count/sum
channels are not loaded for Iw. Missing historical RNG seeds remain missing.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sqlite3
import statistics
import struct
import subprocess
import time
from contextlib import closing
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import lz4.frame
import numpy as np
import smp_bindings
from smp_bindings.events_db import iter_rewiring_events
from smp_bindings.model_state import load_gonum_graph_dump
from smp_bindings.record import RawSimulationRecord, _accumulated_state_files

from common.io.json import fingerprint
from common.io.paths import reject_output_overlap
from common.io.references import portable_path, resolve_path, source_hashes
from common.settings import REPOSITORY_ROOT
from ehk.metrics.evaluation import MeasurementEvaluator
from ehk.metrics.polarization import opinion_peak_count
from ehk.metrics.protocol import METRIC_PROTOCOL, METRIC_REVISION
from ehk.metrics.state import MeasurementRecord
from ehk.metrics.trajectory import pathway_index
from ehk.micro.scenarios import create_scenario_metadata

MODEL = REPOSITORY_ROOT
SMP = Path(smp_bindings.__file__).resolve().parent.parent
AXIS = (0.005, 0.01, 0.03, 0.05, 0.1, 0.3, 0.5, 1.0)
REPOST = (0.0, 0.1, 0.25, 0.5)
NAME = re.compile(
    r"^s_grad_sim(?P<replicate>\d+)_rw(?P<rw>\d+)_dc(?P<dc>\d+)_rt(?P<rt>\d+)_(?P<recommendation>st|op0|op2|op6)$"
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse_run_name(name):
    match = NAME.fullmatch(name)
    if match is None:
        raise ValueError(f"unsupported original main-scan name: {name}")
    d = match.groupdict()
    recommendation = d["recommendation"]
    return dict(
        name=name,
        replicate=int(d["replicate"]),
        alpha=AXIS[int(d["dc"])],
        q=AXIS[int(d["rw"])],
        p=REPOST[int(d["rt"])],
        policy="StructureM9" if recommendation == "st" else "OpinionM9",
        history=0 if recommendation == "st" else int(recommendation[2:]),
    )


def inventory(root):
    "Read run-directory names only; no per-run stat or payload is opened."
    rows = []
    for dataset in ("data1", "data2", "data3"):
        base = Path(root) / dataset / "run"
        with os.scandir(base) as entries:
            for entry in entries:
                if NAME.fullmatch(entry.name) and entry.is_dir(follow_symlinks=False):
                    rows.append(dict(dataset=dataset, run_path=str(base / entry.name), **parse_run_name(entry.name)))
    return sorted(rows, key=lambda r: (r["dataset"], r["name"]))


def _stat(path):
    s = Path(path).stat()
    return dict(size=s.st_size, mtime_ns=s.st_mtime_ns)


def _assert_unchanged(before):
    for path, state in before.items():
        if _stat(path) != state:
            raise RuntimeError(f"source changed during read: {path}")


def _source_files(run_path):
    run_path = Path(run_path)
    names = os.listdir(run_path)
    acc = _accumulated_state_files(names)
    if not acc:
        raise FileNotFoundError(f"no legacy accumulated state: {run_path}")
    return dict(acc=run_path / acc[-1][1], graph=run_path / "graph-0.msgpack", events=run_path / "events.db")


def immutable_database(path):
    "Open without journal/shared-memory writes; reject a nonempty WAL."
    path = Path(path).resolve()
    wal = Path(str(path) + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError(f"nonempty WAL needs explicit consistent local copy: {wal}")
    connection = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    connection.execute("PRAGMA query_only=ON")
    return connection


def _read_exact(stream, n, digest=None):
    chunks, remaining = [], n
    while remaining:
        chunk = stream.read(min(remaining, 1024 * 1024))
        if not chunk:
            raise ValueError("truncated legacy accumulated state")
        chunks.append(chunk)
        remaining -= len(chunk)
        if digest is not None:
            digest.update(chunk)
    return b"".join(chunks)


def _discard(stream, n, digest=None):
    remaining = n
    while remaining:
        block = _read_exact(stream, min(remaining, 1024 * 1024), digest)
        remaining -= len(block)


def _prefix(path, *, first_counts=False, full_opinions=False):
    digest = hashlib.sha256()
    with Path(path).open("rb") as raw:
        with lz4.frame.open(raw, "rb") as stream:
            header = _read_exact(stream, 8, digest)
            rows, agents = struct.unpack("<ii", header)
            if rows < 2 or agents < 1:
                raise ValueError(f"invalid legacy state dimensions: {rows}, {agents}")
            nrows = rows if full_opinions else 2
            opinion_bytes = _read_exact(stream, nrows * agents * 4, digest)
            opinions = np.frombuffer(opinion_bytes, dtype="<f4").reshape(nrows, agents)
            counts = None
            decompressed = 8 + nrows * agents * 4
            if first_counts:
                rest = (rows - nrows) * agents * 4
                _discard(stream, rest, digest)
                count_bytes = _read_exact(stream, 2 * agents * 4 * 2, digest)
                counts = np.frombuffer(count_bytes, dtype="<i2").reshape(2, agents, 4)
                decompressed += rest + len(count_bytes)
            compressed = raw.tell()
    return (
        opinions,
        counts,
        dict(
            steps=rows - 1,
            agents=agents,
            compressed_bytes_read=compressed,
            decompressed_prefix_bytes=decompressed,
            decompressed_prefix_sha256=digest.hexdigest(),
            channels="opinions+first_two_count_rows" if first_counts else "opinions_only",
        ),
    )


def read_initial(run_path, alpha=None):
    """Return legacy first-update h, V/alpha, actual successful R and V.

    m is inferred from the stored float32 state difference; it is not an
    independent validation of V=alpha*m. h uses archived count row 1, whose
    channels are NC,RC,ND,RD. New-author validity follows original-post kh0/p0
    initialization; no unrecorded seed or recommendation list is invented.
    """
    started = time.monotonic()
    run_path = Path(run_path)
    parsed = parse_run_name(run_path.name)
    alpha = parsed["alpha"] if alpha is None else float(alpha)
    if alpha <= 0:
        raise ValueError("m=V/alpha requires a positive influence fraction")
    files = _source_files(run_path)
    before = {str(path): _stat(path) for path in files.values()}
    opinions, counts, io = _prefix(files["acc"], first_counts=True)
    v = float(np.mean(np.abs(opinions[1].astype(float) - opinions[0].astype(float))))
    h = float(np.mean((counts[1, :, 2] > 0) & (counts[1, :, 1] > 0)))
    graph = load_gonum_graph_dump(str(files["graph"]), check_sanity=False)
    graph.add_nodes_from(range(io["agents"]))
    edges = graph.number_of_edges()
    with closing(immutable_database(files["events"])) as database:
        bounds = database.execute("SELECT MIN(step),MAX(step),COUNT(*) FROM events WHERE type='Rewiring'").fetchone()
        if bounds[0] is not None and bounds[0] < 1:
            raise ValueError(f"zero-based rewiring log needs separate mapping audit: {run_path}")
        completed = attempts = 0
        for _, agent, unfollow, follow in iter_rewiring_events(database, 1, 2):
            attempts += 1
            if graph.has_edge(agent, follow):
                continue
            if not graph.has_edge(agent, unfollow):
                raise ValueError("legacy first-update event removes absent edge")
            graph.remove_edge(agent, unfollow)
            graph.add_edge(agent, follow)
            completed += 1
        if graph.number_of_edges() != edges:
            raise ValueError("replacement changed edge count")
    receipt = dict(
        files={key: dict(path=str(path), **before[str(path)]) for key, path in files.items()},
        initial_graph_sha256=sha(files["graph"]),
        events_sha256=sha(files["events"]),
        initial_opinions_sha256=hashlib.sha256(opinions[0].tobytes()).hexdigest(),
        io=io,
        source_unchanged=True,
        sqlite="mode=ro&immutable=1; query_only=ON; nonempty WAL refused",
        event_step_mapping="first completed update is step 1; no rewiring event below 1",
        rewiring_event_bounds=list(bounds),
        m_source="mean absolute stored state difference / alpha; not independent of V",
        h_source="count row1: ND>0 and RC>0; original-post no-history targets",
        rng_provenance="historical seed unavailable; not assigned",
        elapsed_seconds=time.monotonic() - started,
    )
    _assert_unchanged(before)
    return dict(
        **parsed,
        dataset=run_path.parent.parent.name,
        run_path=str(run_path),
        h=h,
        m=v / alpha,
        R=completed / io["agents"],
        V=v,
        nodes=io["agents"],
        completed=completed,
        attempts=attempts,
        step=io["steps"],
        receipt=receipt,
    )


def _metadata(run_path, metadata):
    d = parse_run_name(Path(run_path).name)
    if metadata is None:
        metadata = create_scenario_metadata(
            d["name"],
            influence=d["alpha"],
            rewiring=d["q"],
            repost_rate=d["p"],
            recsys_type=d["policy"],
            post_retain_count=d["history"],
        )
    if metadata.UniqueName != d["name"]:
        raise ValueError("metadata identifies another run")
    # Explicit original-design collection declaration only, never a seed.
    return replace(metadata, AgentNumber=True, OpinionSum=True, RewiringEvent=True, PostEvent=True)


def measure_iw(run_path, metadata=None, *, activity_intervals=None):
    """Recompute canonical metric6 Iw using opinions only and lazy RAM graphs.

    Returns sampled Ip/Ih/Is as lists. Consumers decide whether to persist them
    externally. Graph caches are in RAM only; no RawSimulationRecord.load,
    analysis adapter, native runtime, graph cache file or trajectory writer is
    called. Canonical KDE sampling uses the recorded completed-step seed.
    """
    started = time.monotonic()
    run_path = Path(run_path)
    metadata = _metadata(run_path, metadata)
    files = _source_files(run_path)
    before = {str(path): _stat(path) for path in files.values()}
    opinions, _, io = _prefix(files["acc"], full_opinions=True)
    raw = RawSimulationRecord(str(run_path.parent), metadata)
    if not raw.is_finished or not raw.is_sanitized:
        raise ValueError("legacy run is incomplete")
    raw.dispose()
    raw.opinions, raw.agents, raw.max_step = opinions, io["agents"], io["steps"]
    raw.events_db = immutable_database(files["events"])
    evaluator = MeasurementEvaluator(method="binned", bins=4081)
    try:
        view = MeasurementRecord.from_saved_record(raw)
        steps, ih, ip, isub = evaluator.indices(view)
        iw = pathway_index(ip, ih, endpoint_complement=True)
        peaks = opinion_peak_count(opinions[-1], min_peak_distance=50)
        windows = []
        for start, stop in activity_intervals or ():
            if not 0 <= start < stop <= raw.max_step:
                raise ValueError("activity interval outside saved history")
            delta = opinions[start + 1 : stop + 1].astype(float) - opinions[start:stop].astype(float)
            windows.append(dict(start=start, stop=stop, V=float(np.mean(np.abs(delta)))))
        cache_count = dict(stored_graphs=len(raw.graphs_stored), reconstructed_graphs=len(raw.graphs))
    finally:
        raw.dispose()
        evaluator.clear()
    _assert_unchanged(before)
    return dict(
        name=run_path.name,
        Iw=iw,
        terminal_peaks=peaks,
        step=io["steps"],
        sample_count=len(steps),
        steps=steps.tolist(),
        Ip=ip.tolist(),
        Ih=ih.tolist(),
        Is=isub.tolist(),
        activity_intervals=windows,
        metric_revision=METRIC_REVISION,
        protocol=asdict(METRIC_PROTOCOL),
        graph_cache="RAM only",
        graph_cache_counts=cache_count,
        rng_provenance="historical initialization seed unavailable; not assigned",
        source_unchanged=True,
        io=io,
        files={k: dict(path=str(v), **before[str(v)]) for k, v in files.items()},
        elapsed_seconds=time.monotonic() - started,
    )


def _write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _git(path):
    return dict(
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip(),
        status=subprocess.check_output(["git", "status", "--porcelain"], cwd=path, text=True),
    )


def _cached_iw(database, name):
    # This legacy archive contains more than one analysis_id, including within
    # metric revision 6. Select its unique original-data1 record by identity,
    # then validate the stored key rather than inventing one global analysis.
    with closing(immutable_database(database)) as connection:
        rows = connection.execute(
            "SELECT key,body FROM documents WHERE namespace=? "
            "AND json_extract(body,'$.name')=? "
            "AND json_extract(body,'$.origin')=?",
            ("ehk-paper-statistics-v3", name, "original-data1"),
        ).fetchall()
    if len(rows) != 1:
        raise ValueError(f"expected one original-data1 record, found {len(rows)}: {name}")
    key, body = rows[0]
    d = json.loads(body)
    if key != fingerprint([d["analysis_id"], d["origin"], name]):
        raise ValueError("stored statistics identity/key mismatch")
    if d["metric_revision"] != METRIC_REVISION:
        raise ValueError("cached metric revision differs from current canonical protocol")
    return dict(
        Iw=d["pathway_integral"],
        metric_revision=d["metric_revision"],
        analysis_id=d["analysis_id"],
        terminal_peaks=d["last_opinion_peak_count"],
        protocol=d["protocol"],
    )


def protocol_comparison(cached_protocol, current_metric_protocol):
    "Separate numerical convention equality from source-code provenance."
    metric_differences = {
        key: dict(cached=cached_protocol.get("metrics", {}).get(key), current=value)
        for key, value in current_metric_protocol.items()
        if cached_protocol.get("metrics", {}).get(key) != value
    }
    source_differences = {}
    for group, base in (("analysis_sources", MODEL), ("binding_sources", SMP / "smp_bindings")):
        changed = {}
        for name, stored_hash in cached_protocol.get(group, {}).items():
            path = base / name
            current_hash = sha(path) if path.is_file() else None
            if current_hash != stored_hash:
                changed[name] = dict(
                    cached_sha256=stored_hash,
                    current_sha256=current_hash,
                    current_path=path.relative_to(base).as_posix(),
                    exists=path.is_file(),
                )
        source_differences[group] = changed
    return dict(
        metric_fields_identical=not metric_differences,
        metric_differences=metric_differences,
        source_provenance_differences=source_differences,
    )


def current_go_comparison(grouped, source, *, base):
    "Compare with already-computed, independently initialized native output."
    if source is None:
        return dict(available=False)
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(source)
    with source.open(newline="") as f:
        current = [
            r
            for r in csv.DictReader(f)
            if r["column"] == "epsilon"
            and float(r["epsilon"]) == 0.45
            and int(r["k_n"]) == 15
            and int(r["k_r"]) == 10
            and float(r["alpha"]) == 0.05
            and float(r["q"]) == 0.05
        ]
    result = []
    for group in grouped:
        for metric in ("h", "m", "R", "V"):
            ref = next(r for r in current if r["policy"] == group["policy"] and r["metric"] == metric)
            old = group[f"mean_{metric}"]
            new = float(ref["mean"])
            result.append(
                dict(
                    dataset=group["dataset"],
                    policy=group["policy"],
                    metric=metric,
                    historical_n=group["n"],
                    historical_mean=old,
                    current_n=int(ref["repeats"]),
                    current_mean=new,
                    relative_difference=old / new - 1,
                )
            )
    offsets = []
    for dataset in ("data1", "data2", "data3", "pooled"):
        s = next(r for r in grouped if r["dataset"] == dataset and r["policy"] == "StructureM9")
        o = next(r for r in grouped if r["dataset"] == dataset and r["policy"] == "OpinionM9")
        offsets.append(
            dict(
                dataset=dataset,
                log_ratio_algorithm_offset=math.log10((o["mean_h"] / o["mean_m"]) / (s["mean_h"] / s["mean_m"])),
            )
        )
    return dict(
        available=True,
        source=portable_path(source, base=base),
        source_sha256=sha(source),
        initialization_pairing="independent historical and current initializations; no paired-run assumption",
        interpretation="generator consistency check; archived m=V/alpha is not independent validation of V",
        comparisons=result,
        algorithm_offsets=offsets,
    )


def collect_initial(root, output, *, benchmark=True, stats=None, calibration=None):
    output = Path(output).resolve()
    source = Path(root).resolve()
    if benchmark and stats is None:
        raise ValueError("--stats is required for the Iw benchmark")
    protected = [source, MODEL / "src", MODEL / "experiments", SMP]
    protected += [Path(p).resolve() for p in (stats, calibration) if p is not None]
    reject_output_overlap(output, protected)
    if (output / "historical_initial.json").exists():
        raise ValueError("use a new output directory; completed historical receipts are immutable")
    output.mkdir(parents=True, exist_ok=True)
    selected = [
        r for r in inventory(root) if r["alpha"] == 0.05 and r["q"] == 0.05 and r["p"] == 0 and r["history"] == 0
    ]
    if not selected:
        raise ValueError("no default kh0/p0 initial runs found")
    summaries = []
    receipts = []
    for j, item in enumerate(selected, 1):
        result = read_initial(item["run_path"], item["alpha"])
        receipt = result.pop("receipt")
        for item in receipt["files"].values():
            item["path"] = portable_path(item["path"], base=output)
        result["run_path"] = portable_path(result["run_path"], base=output)
        receipts.append(dict(name=result["name"], dataset=result["dataset"], **receipt))
        summaries.append(result)
        print(f"initial {j}/{len(selected)} {item['dataset']}/{item['name']}", flush=True)
    _write_csv(output / "historical_initial.csv", summaries)
    grouped = []
    for dataset in ("data1", "data2", "data3", "pooled"):
        for policy in ("StructureM9", "OpinionM9"):
            rs = [r for r in summaries if r["policy"] == policy and (dataset == "pooled" or r["dataset"] == dataset)]
            grouped.append(
                dict(
                    dataset=dataset,
                    policy=policy,
                    n=len(rs),
                    **{f"mean_{k}": statistics.mean(r[k] for r in rs) for k in ("h", "m", "R", "V")},
                    **{f"sd_{k}": statistics.stdev(r[k] for r in rs) for k in ("h", "m", "R", "V")},
                )
            )
    _write_csv(output / "historical_initial_summary.csv", grouped)
    benchmarks = []
    if benchmark:
        for suffix in ("st", "op0"):
            name = f"s_grad_sim0_rw3_dc3_rt0_{suffix}"
            r = measure_iw(source / "data1/run" / name)
            stored = _cached_iw(stats, name)
            delta = r["Iw"] - stored["Iw"]
            for item in r["files"].values():
                item["path"] = portable_path(item["path"], base=output)
            benchmarks.append(
                dict(
                    name=name,
                    recomputed=r,
                    cached=stored,
                    difference=delta,
                    peak_match=r["terminal_peaks"] == stored["terminal_peaks"],
                    protocol_comparison=protocol_comparison(stored["protocol"], r["protocol"]),
                )
            )
            print(
                f"Iw benchmark {name}: Iw={r['Iw']:.12g} cached={stored['Iw']:.12g} diff={delta:.3g} "
                f"samples={r['sample_count']} seconds={r['elapsed_seconds']:.2f}",
                flush=True,
            )
    receipt = dict(
        schema="ehk-historical-initial-readonly-v2",
        path_base="manifest-directory",
        generated_utc=datetime.now(timezone.utc).isoformat(),
        source_root=portable_path(source, base=output),
        source_code_sha256=source_hashes([Path(__file__)], root=MODEL),
        model=_git(MODEL),
        smp=_git(SMP),
        metric_revision=METRIC_REVISION,
        protocol=asdict(METRIC_PROTOCOL),
        selected_runs=len(selected),
        source_write_operations=0,
        sqlite="mode=ro&immutable=1, query_only=ON, no nonempty WAL",
        no_new_simulations=True,
        missing_seeds_not_assigned=True,
        m_is_V_div_alpha=True,
        initialization_pairing="not assumed; initial graph/opinion hashes recorded independently",
        per_run=receipts,
        summary=grouped,
        canonical_benchmarks=benchmarks,
        comparison_to_current_go=current_go_comparison(grouped, calibration, base=output),
        output_hashes={
            name: sha(output / name) for name in ("historical_initial.csv", "historical_initial_summary.csv")
        },
    )
    (output / "historical_initial.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--calibration", type=Path, help="Optional external native summary.csv")
    parser.add_argument("--skip-iw-benchmark", action="store_true")
    args = parser.parse_args()
    root = resolve_path(args.root, base=Path.cwd())
    stats = resolve_path(args.stats, base=Path.cwd()) if args.stats is not None else None
    calibration = resolve_path(args.calibration, base=Path.cwd()) if args.calibration is not None else None
    collect_initial(root, args.output, benchmark=not args.skip_iw_benchmark, stats=stats, calibration=calibration)
