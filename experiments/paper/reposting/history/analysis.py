"""Fixed-grid, seed-block estimates from canonical SQLite observations only."""

from __future__ import annotations

from copy import deepcopy
from inspect import getsourcefile
from pathlib import Path

import numpy as np
import pandas as pd

from common.experiments.plans import read_plan
from common.io.atomic import atomic_path
from common.io.json import atomic_json, fingerprint, sha
from common.io.references import portable_path, resolve_path
from common.statistics import student_t_mean_interval
from common.storage.documents import DocumentStore, encode_document
from common.storage.tables import write_document_table
from ehk.analysis.trajectories import first_threshold_attainment

from .design import METRICS, POLICIES
from .store import HistoryStore

INDEX = ["alpha", "q", "p", "replicate"]
EXTRA = ("iw", "mean_rewire_step", "active_step")
ATTAINMENT_METRIC = "first_attainment_is_0p8"
ATTAINMENT_THRESHOLD = .8
ADDITIONAL_MEAN_METRICS = ("mean_rewire_step", ATTAINMENT_METRIC)


def _record_content(record):
    """Identity of measurements and producer content, independent of mounts."""
    value = deepcopy(record)
    value.get("raw", {}).pop("path", None)
    value.get("raw", {}).pop("path_base", None)
    source = value.get("provenance", {}).get("source_identity", {})
    source.get("producer", {}).pop("study_path", None)
    binding = value.get("provenance", {}).get("binding", {})
    binding.pop("binary", None)
    binding.get("inputs", {}).pop("source", None)
    return value


def estimate(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite independent block estimate")
    result = student_t_mean_interval(values)
    return dict(n_blocks=result.n, mean=result.mean, ci95_low=result.lo, ci95_high=result.hi)


def _attainment(record):
    """Derive panel d from saved samples, leaving authenticated records unchanged."""
    indices = np.asarray(record["indices"], dtype=float)
    peaks = record["summary"].get("opinion_peak_count")
    if isinstance(peaks, bool) or not isinstance(peaks, (int, np.integer)) or peaks < 1:
        raise ValueError("history d requires recorded terminal opinion_peak_count; remeasure missing endpoints")
    crossing = first_threshold_attainment(indices[:, 0], indices[:, 2], ATTAINMENT_THRESHOLD)
    eligible = peaks >= 2
    return dict(
        attainment_eligible=eligible,
        attainment_reached=bool(eligible and crossing.reached),
        first_attainment_is_0p8=crossing.time if eligible and crossing.reached else np.nan,
        attainment_lower_step=crossing.lower_step if eligible and crossing.reached else np.nan,
        attainment_upper_step=crossing.upper_step if eligible and crossing.reached else np.nan,
        attainment_threshold=ATTAINMENT_THRESHOLD,
    )


def _attainment_tables(runs, replicates):
    """Equal-block estimates conditional on observed attainment in multi-peak runs.

    Missing blocks are exported with explicit coverage and no confidence limits.
    The publication renderer requires the planned six populated blocks.
    """
    blocks, means = [], []
    for identity, condition in runs.groupby(["policy", "kh", "p"]):
        independent = []
        for replicate in range(replicates):
            block = condition[condition.replicate == replicate]
            eligible = block[block.attainment_eligible]
            reached = eligible[eligible.attainment_reached]
            value = float(reached[ATTAINMENT_METRIC].mean()) if len(reached) else np.nan
            if len(reached):
                independent.append(value)
            blocks.append(dict(zip(["policy", "kh", "p"], identity), replicate=replicate,
                               metric=ATTAINMENT_METRIC, n_runs=len(block), n_eligible=len(eligible),
                               n_reached=len(reached), n_unreached=len(eligible)-len(reached),
                               n_excluded=len(block)-len(eligible), mean=value))
        eligible = condition[condition.attainment_eligible]
        reached = eligible[eligible.attainment_reached]
        complete = len(independent) == replicates
        estimate_row = (estimate(independent) if complete else
                        dict(n_blocks=len(independent), mean=float(np.mean(independent)) if independent else np.nan,
                             ci95_low=np.nan, ci95_high=np.nan))
        means.append(dict(zip(["policy", "kh", "p"], identity), metric=ATTAINMENT_METRIC,
                          n_runs=len(condition), n_eligible=len(eligible), n_reached=len(reached),
                          n_unreached=len(eligible)-len(reached), n_excluded=len(condition)-len(eligible),
                          population_std=float(reached[ATTAINMENT_METRIC].std(ddof=0)) if len(reached) else np.nan,
                          **estimate_row))
    return pd.DataFrame(blocks), pd.DataFrame(means)


def _contrasts(frame, kind):
    pairs = []
    if kind == "policy":
        conditions = [(None, kh) for kh in sorted(frame.kh.unique())]
    else:
        conditions = [(policy, kh) for policy in sorted(frame.policy.unique()) for kh in (2, 6)]
    for policy, kh in conditions:
        left = frame[(frame.kh == kh) & (frame.policy == (policy or "OpinionM9"))].set_index(INDEX)
        right = frame[(frame.kh == (0 if policy else kh)) & (frame.policy == (policy or "StructureM9"))].set_index(
            INDEX
        )
        if set(left.index) != set(right.index):
            raise ValueError("unmatched current policy/history coordinates")
        left = left.loc[right.index]
        if not (left.initial_physical_sha256 == right.initial_physical_sha256).all():
            raise ValueError("paired contrast lacks common actual physical initial states")
        delta = left[list((*METRICS, *EXTRA))] - right[list((*METRICS, *EXTRA))]
        for scope, groups in (("overall", ["replicate"]), ("per_p", ["p", "replicate"])):
            for identity, block in delta.groupby(groups):
                identity = identity if isinstance(identity, tuple) else (identity,)
                for metric in (*METRICS, *EXTRA):
                    pairs.append(
                        dict(
                            kind=kind,
                            policy=policy,
                            kh=kh,
                            scope=scope,
                            **dict(zip(groups, identity)),
                            metric=metric,
                            difference=float(block[metric].mean()),
                        )
                    )
    return pd.DataFrame(pairs)


def _summarize_contrasts(blocks):
    rows = []
    for scope in ("overall", "per_p"):
        keys = ["kh", "metric"] + (["p"] if scope == "per_p" else [])
        if blocks.policy.notna().any():
            keys = ["policy", *keys]
        for identity, block in blocks[blocks.scope == scope].groupby(keys):
            e = estimate(block.difference)
            rows.append(dict(scope=scope, **dict(zip(keys, identity)), mean_difference=e.pop("mean"), **e))
    return pd.DataFrame(rows)


def analyze(directory, output):
    """Export a portable SQLite analysis and authenticated CSV; no raw/runtime access."""
    directory = resolve_path(directory, base=Path.cwd())
    output = Path(output).resolve()
    plan = read_plan(directory / "plan.json")
    with HistoryStore(directory, readonly=True) as store:
        store.bind(plan)
        saved = store.runs(plan)
    if len(saved) != len(plan["tasks"]):
        raise ValueError("history study incomplete; final analysis requires every planned observation")
    if set(plan["parameters"]["policies"]) != set(POLICIES):
        raise ValueError("paired paper comparison requires both recommendation policies")
    records = []
    for row in saved:
        task, record = row["task"], row["record"]
        records.append(
            dict(
                id=task["id"],
                policy=task["policy"],
                alpha=task["alpha"],
                q=task["q"],
                p=task["p"],
                kh=task["history"],
                replicate=task["replicate"],
                **record["summary"],
                **_attainment(record),
            )
        )
    runs = pd.DataFrame(records)
    if not (runs.groupby("replicate").initial_physical_sha256.nunique() == 1).all():
        raise ValueError("a replicate block contains different actual initial states")
    if not np.isfinite(runs[list((*METRICS, *EXTRA))].to_numpy()).all():
        raise ValueError("nonfinite mandatory observations")
    means = []
    for identity, block in runs.groupby(["policy", "kh", "p"]):
        for metric in (*METRICS, "mean_rewire_step"):
            independent = block.groupby("replicate")[metric].mean()
            e = estimate(independent)
            means.append(
                dict(
                    zip(["policy", "kh", "p"], identity),
                    metric=metric,
                    n_runs=len(block),
                    population_std=float(block[metric].std(ddof=0)),
                    **e,
                )
            )
    attainment_blocks, attainment_means = _attainment_tables(runs, plan["parameters"]["replicates"])
    means = pd.concat([pd.DataFrame(means), attainment_means], ignore_index=True)
    policy_blocks, history_blocks = _contrasts(runs, "policy"), _contrasts(runs, "history")
    policy_contrasts, history_effects = _summarize_contrasts(policy_blocks), _summarize_contrasts(history_blocks)
    baseline = history_blocks[history_blocks.scope == "per_p"]
    p0 = baseline[baseline.p == 0].set_index(["policy", "kh", "replicate", "metric"])
    p_blocks = []
    for row in baseline[baseline.p > 0].itertuples():
        p_blocks.append(
            dict(
                policy=row.policy,
                kh=row.kh,
                p=row.p,
                replicate=row.replicate,
                metric=row.metric,
                difference=row.difference - p0.loc[(row.policy, row.kh, row.replicate, row.metric), "difference"],
            )
        )
    p_effects = []
    for identity, block in pd.DataFrame(
        p_blocks, columns=["policy", "kh", "p", "replicate", "metric", "difference"]
    ).groupby(["policy", "kh", "p", "metric"]):
        e = estimate(block.difference)
        p_effects.append(dict(zip(["policy", "kh", "p", "metric"], identity), mean_difference=e.pop("mean"), **e))
    # Container bytes remain authenticated by HistoryStore. A raw locator is
    # deliberately excluded only from this derived scientific identity.
    source_identity = fingerprint(
        [dict(task=row["task"], record=fingerprint(encode_document(_record_content(row["record"])))) for row in saved]
    )
    binding = dict(
        schema=3,
        plan_fingerprint=plan["plan_fingerprint"],
        source_documents=source_identity,
        estimator_sha256=sha(Path(__file__)),
        confidence=0.95,
        independent_unit="initial-state seed block",
        grid_weighting="equal fixed alpha/q cells within each block",
        multiplicity="unadjusted",
        metric_protocol="canonical B4081; panel d: first sampled Is=.8 upcrossing, linearly interpolated in raw steps",
        attainment=dict(metric=ATTAINMENT_METRIC, threshold=ATTAINMENT_THRESHOLD,
                        helper_source_sha256=sha(Path(getsourcefile(first_threshold_attainment))),
                        cohort="terminal opinion_peak_count >=2; observed attainers only",
                        weighting="equal attained-cell means within each seed block, then equal block means",
                        unreached="not assigned a terminal-step time; counts retained per block and condition",
                        complete_blocks=bool(attainment_means.n_blocks.eq(plan["parameters"]["replicates"]).all()),
                        incomplete_conditions=attainment_means.loc[
                            attainment_means.n_blocks.ne(plan["parameters"]["replicates"]),
                            ["policy", "kh", "p", "n_blocks", "n_eligible", "n_reached"]].to_dict("records")),
    )
    tables = {
        "runs": runs,
        "means": means.loc[lambda frame: frame.metric.isin(METRICS)],
        "means_additional": means.loc[lambda frame: frame.metric.isin(ADDITIONAL_MEAN_METRICS)],
        "attainment_seed_blocks": attainment_blocks,
        "policy_contrasts": policy_contrasts[
            (policy_contrasts.scope == "per_p") & policy_contrasts.metric.isin(METRICS)
        ].drop(columns="scope"),
        "policy_contrasts_additional": policy_contrasts[
            (policy_contrasts.scope == "per_p") & ~policy_contrasts.metric.isin(METRICS)
        ].drop(columns="scope"),
        "policy_contrasts_overall": policy_contrasts[policy_contrasts.scope == "overall"].drop(columns=["scope", "p"]),
        "history_effects": history_effects,
        "history_seed_blocks": history_blocks,
        "policy_seed_blocks": policy_blocks,
        "p_interactions": pd.DataFrame(p_effects),
    }
    output.mkdir(parents=True, exist_ok=True)
    with atomic_path(output / "analysis.sqlite") as temporary:
        with DocumentStore(temporary) as derived:
            for name, table in tables.items():
                write_document_table(derived, name, table)
            derived.put("ehk-history-analysis-v1", "complete", binding)
            derived.seal()
    for name, table in tables.items():
        with atomic_path(output / f"{name}.csv") as temporary:
            table.to_csv(temporary, index=False)
    receipt = dict(
        **binding,
        study=portable_path(directory, base=output),
        path_base="manifest",
        completed_runs=len(runs),
        independent_blocks=plan["parameters"]["replicates"],
        selection=plan["selection"],
        database_sha256=sha(output / "analysis.sqlite"),
        files={f"{name}.csv": sha(output / f"{name}.csv") for name in tables},
    )
    atomic_json(output / "analysis_receipt.json", receipt)
    return dict(
        output=str(output),
        completed_runs=len(runs),
        independent_blocks=plan["parameters"]["replicates"],
        analysis_receipt_sha256=sha(output / "analysis_receipt.json"),
        attainment_complete_blocks=binding["attainment"]["complete_blocks"],
        attainment_incomplete_conditions=binding["attainment"]["incomplete_conditions"],
    )
