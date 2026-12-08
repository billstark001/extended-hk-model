"""Run only the first native EHK opportunity and retain compact evidence.

The original Go generator owns ER initialization, opinions, recommendation,
influence and actual network updates. Full states never leave its RAM.
All generated records, tables, receipts and figures go to an explicit output
directory. The collector never writes graphs or complete opinions.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import statistics
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from common.io.paths import reject_output_overlap
from common.io.references import portable_path, resolve_path, source_hashes
from common.runtime.concurrency import parse_concurrency
from common.settings import REPOSITORY_ROOT
from experiments.paper.main_scan.initial_activity.analytic import (
    Parameters,
    approximation_metadata,
    global_estimates,
    m9_slot_counts,
)
from experiments.paper.main_scan.initial_activity.runtime import build_collector

HERE = Path(__file__).resolve().parent
METRICS = ("h", "m", "R", "V")
POLICIES = ("StructureM9", "OpinionM9")
SEED1, SEED2 = 20261205, 1844712


def design():
    rows = []

    def add(column, scale, x, epsilon=0.45, k_n=15, k_r=10, alpha=0.05, q=0.05):
        ranked, exploration = m9_slot_counts(k_r)
        rows.append(
            dict(
                column=column,
                scale=scale,
                x=x,
                epsilon=epsilon,
                k_n=k_n,
                k_r=k_r,
                alpha=alpha,
                q=q,
                n=500,
                ranked=ranked,
                exploration=exploration,
            )
        )

    for scale, (kn, kr) in enumerate(((6, 4), (15, 10), (30, 20))):
        for epsilon in (0.1, 0.2, 0.3, 0.45, 0.6, 0.8):
            add("epsilon", scale, epsilon, epsilon=epsilon, k_n=kn, k_r=kr)
    for scale, size in enumerate((0.025, 0.05, 0.1)):
        for ratio in (0.25, 0.5, 1.0, 2.0, 4.0):
            add("rate_ratio", scale, ratio, alpha=size / math.sqrt(ratio), q=size * math.sqrt(ratio))
    for scale, budget in enumerate((12, 24, 48)):
        for numerator, denominator in ((1, 3), (1, 2), (1, 1), (2, 1), (3, 1)):
            kn = budget * numerator // (numerator + denominator)
            kr = budget - kn
            if not (kn / kr == numerator / denominator):
                raise ValueError("exposure design must use exact integer list budgets")
            add("exposure_ratio", scale, kn / kr, k_n=kn, k_r=kr)
    return rows


def key(row):
    return "e{epsilon:g}_n{k_n}_r{k_r}_a{alpha:.12g}_q{q:.12g}".format(**row)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    rows = list(rows)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_cell(binary, row, repeats, payload):
    command = [
        str(binary),
        "-repeats",
        str(repeats),
        "-nodes",
        str(row["n"]),
        "-bins",
        "1",
        "-epsilon",
        str(row["epsilon"]),
        "-follow",
        str(row["k_n"]),
        "-recommended",
        str(row["k_r"]),
        "-alpha",
        repr(row["alpha"]),
        "-q",
        repr(row["q"]),
        "-seed1",
        str(SEED1),
        "-seed2",
        str(SEED2),
        "-noise",
        ".1",
        "-mix-rate",
        ".1",
    ]
    started = time.monotonic()
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    data = json.loads(result.stdout)
    if not (data["metric_order"] == list(METRICS)):
        raise ValueError("native collector returned an incompatible metric order")
    if not (len(data["runs"]) == 2 * repeats):
        raise ValueError("native collector returned an unexpected run count")
    target = payload / (key(row) + ".json.gz")
    with gzip.open(target, "wt") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
    return key(row), data, dict(path=str(target), sha256=sha(target), elapsed_seconds=time.monotonic() - started)


def summarize(row, data, repeats):
    from scipy.stats import t

    result = []
    p = Parameters(epsilon=row["epsilon"], k_n=row["k_n"], k_r=row["k_r"], alpha=row["alpha"], q=row["q"])
    critical = float(t.ppf(0.975, repeats - 1))
    for policy in POLICIES:
        records = [r for r in data["runs"] if r["policy"] == policy]
        if not (len(records) == repeats):
            raise ValueError("a policy lacks the requested independent initializations")
        estimates = global_estimates(policy, p, intervals=1600)
        for metric in METRICS:
            values = [r[metric] for r in records]
            mean = statistics.mean(values)
            sd = statistics.stdev(values)
            half = critical * sd / math.sqrt(repeats)
            result.append(
                {
                    **row,
                    "policy": policy,
                    "metric": metric,
                    "estimate": estimates[metric],
                    "mean": mean,
                    "sd_between_initials": sd,
                    "ci_low": mean - half,
                    "ci_high": mean + half,
                    "repeats": repeats,
                    "agent_updates": repeats * row["n"],
                }
            )
    return result


def validate(all_data, cells, repeats):
    max_identity = max(r["max_update_residual"] for d in all_data.values() for r in d["runs"])
    max_global_identity = max(abs(r["V"] - d["config"]["alpha"] * r["m"]) for d in all_data.values() for r in d["runs"])
    if not (max_identity < 1e-13 and max_global_identity < 1e-13):
        raise ValueError("native opinion updates violate V=alpha*m")
    invalid = sum(r["invalid_concordant_targets"] for d in all_data.values() for r in d["runs"])
    if not (invalid == 0):
        raise ValueError("native initial recommendations contain invalid follow targets")
    for d in all_data.values():
        grouped = {}
        for record in d["runs"]:
            grouped.setdefault(record["repeat"], []).append(record)
            if not (record["completed"] == round(record["R"] * d["config"]["nodes"])):
                raise ValueError("completed edge changes do not match the native rewiring rate")
        if not (len(grouped) == repeats):
            raise ValueError("native repeats are missing or duplicated")
        if not (all(len(g) == 2 and g[0]["initial_sha256"] == g[1]["initial_sha256"] for g in grouped.values())):
            raise ValueError("native policies do not have paired identical initial states")
    # Different alpha/q values must leave the initial exposure coefficients
    # unchanged, even though completed rewiring draws need not be identical.
    rate_rows = [r for r in cells if r["column"] == "rate_ratio"]
    reference_row = rate_rows[0] if rate_rows else cells[0]
    reference = {(r["policy"], r["repeat"]): r for r in all_data[key(reference_row)]["runs"]}
    coefficient_gap = 0.0
    for row in rate_rows:
        for record in all_data[key(row)]["runs"]:
            base = reference[record["policy"], record["repeat"]]
            if not (record["initial_sha256"] == base["initial_sha256"]):
                raise ValueError("native rate sweep changed the paired initialization")
            coefficient_gap = max(coefficient_gap, abs(record["h"] - base["h"]), abs(record["m"] - base["m"]))
    if not (coefficient_gap < 1e-13):
        raise ValueError("initial h or m changed with alpha/q under identical initial states")
    return dict(
        paired_initial_hashes=True,
        native_completed_edges_verified=True,
        max_agent_update_residual=max_identity,
        max_global_V_minus_alpha_m=max_global_identity,
        max_h_m_gap_across_alpha_q=coefficient_gap,
        invalid_initial_targets=invalid,
        full_states_persisted=False,
        uncertainty_unit="independent initialization",
        rate_ratio_duplicate_coefficients_not_pooled=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=256)
    parser.add_argument("--concurrency", type=parse_concurrency, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--micro-source", type=Path, required=True, help="Explicit original SMP Go source checkout")
    parser.add_argument("--design", choices=("sweep", "default"), default="sweep")
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("at least two independent initializations are required")
    args.output = args.output.expanduser().resolve()
    args.micro_source = resolve_path(args.micro_source, base=Path.cwd())
    reject_output_overlap(args.output, (REPOSITORY_ROOT / "src", REPOSITORY_ROOT / "experiments", args.micro_source))
    if (args.output / "provenance.json").exists():
        raise ValueError("use a new output directory; completed calibrations are immutable")
    args.output.mkdir(parents=True, exist_ok=True)
    payload = args.output / "records"
    payload.mkdir(exist_ok=True)
    cells = design()
    if args.design == "default":
        cells = [r for r in cells if r["column"] == "epsilon" and r["scale"] == 1 and r["epsilon"] == 0.45]
    unique = {key(row): row for row in cells}
    write_csv(args.output / "design.csv", cells)
    write_csv(
        args.output / "seeds.csv",
        [dict(repeat=j, seed1=f"0x{SEED1 + j:016x}", seed2=f"0x{SEED2 + j:016x}") for j in range(args.repeats)],
    )
    started = datetime.now(timezone.utc).isoformat()
    with tempfile.TemporaryDirectory(prefix="ehk-initial-build-") as temporary:
        binary, binding = build_collector(Path(temporary), args.micro_source, base=args.output)
        all_data, records = {}, {}
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            pending = {pool.submit(run_cell, binary, row, args.repeats, payload): k for k, row in unique.items()}
            for i, future in enumerate(as_completed(pending), 1):
                k, data, record = future.result()
                all_data[k], records[k] = data, record
                print(f"{i}/{len(unique)} {k} ({record['elapsed_seconds']:.1f}s)", flush=True)
    validations = validate(all_data, cells, args.repeats)
    summary = [out for row in cells for out in summarize(row, all_data[key(row)], args.repeats)]
    write_csv(args.output / "summary.csv", summary)
    (args.output / "validation.json").write_text(json.dumps(validations, indent=2) + "\n")
    sources = source_hashes(
        [p for p in sorted(HERE.rglob("*")) if p.is_file() and p.suffix in (".py", ".go", ".mod", ".sum")],
        root=REPOSITORY_ROOT,
    )
    for record in records.values():
        record["path"] = portable_path(record["path"], base=args.output)
    provenance = dict(
        schema="ehk-initial-activity-sweep-v2",
        path_base="manifest-directory",
        started_utc=started,
        finished_utc=datetime.now(timezone.utc).isoformat(),
        binding=binding,
        python=dict(version=platform.python_version()),
        design_rows=len(cells),
        unique_parameter_cells=len(unique),
        policies=list(POLICIES),
        repeats_per_cell_policy=args.repeats,
        native_one_step_runs=len(unique) * args.repeats * 2,
        nodes=500,
        noise_std=0.1,
        mix_rate=0.1,
        repost_probability=0,
        history=0,
        initialization="original Go directed ER + iid Uniform[-1,1]",
        seed_protocol="PCG64DXSMV1; seeds.csv; identical seed pair across policies/cells",
        persistence="scalar run records only; graphs, opinion arrays and exposure lists never written",
        uncertainty="mean and 95% Student t interval over independent initialization-level means",
        approximation=approximation_metadata(),
        source_sha256=sources,
        payloads=records,
        outputs={
            name: dict(path=name, sha256=sha(args.output / name))
            for name in ("design.csv", "seeds.csv", "summary.csv", "validation.json")
        },
    )
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(dict(summary_rows=len(summary), **validations)), flush=True)


if __name__ == "__main__":
    main()
