"""Paper statistics modes and input selection; formulas and persistence live in ehk.analysis."""

import os
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Callable

from common.experiments.registry import TaskRegistry
from common.runtime.concurrency import validate_concurrency
from ehk.analysis.locations import statistics_database
from ehk.analysis.models import AnalysisOptions, FirstPassage, PlanSummary
from ehk.analysis.records import ScenarioStatistics
from ehk.analysis.statistics import analyze_statistics
from ehk.analysis.tasks import AnalysisConfig, get_statistics, statistics_complete, statistics_with_peaks_complete
from ehk.domain import ScenarioMetadata
from ehk.metrics.pathway import EXCESS_THRESHOLD, OBSERVATION_INTERVAL, SEPARATION_THRESHOLD
from ehk.metrics.protocol import METRIC_REVISION
from ehk.micro.observables import c
from experiments.paper import protocols as cfg
from experiments.paths import SMP_PROBE_BINARY
from experiments.workspaces import instance_name as resolve_instance_name
from experiments.workspaces import workspace_dir

# These 3 lists control which common statistics are present for each mode.
EPS_COMMON_STATS = [
    "step",
    "active_step",
    "active_step_threshold",
    "g_index_mean_active",
    "x_indices",
    "h_index",
    "p_index",
    "g_index",
    "pathway_integral",
    "rho_edge",
    "rho_post",
    "event_count",
    "event_step_mean",
    "triads",
    "x_mean_vars",
    "mean_vars_smpl",
    "last_community_count",
    "last_community_sizes",
    "last_opinion_peak_count",
]

GRAD_COMMON_STATS = [
    "step",
    "active_step",
    "active_step_threshold",
    "g_index_mean_active",
    "x_indices",
    "h_index",
    "p_index",
    "g_index",
    "pathway_integral",
    "rho_edge",
    "rho_post",
    "event_count",
    "event_step_mean",
    "triads",
    "x_mean_vars",
    "mean_vars_smpl",
    "last_opinion_peak_count",
]

REP_COMMON_STATS = [
    "step",
    "active_step",
    "active_step_threshold",
    "g_index_mean_active",
    "x_indices",
    "h_index",
    "p_index",
    "g_index",
    "pathway_integral",
    "rho_edge",
    "rho_post",
    "event_count",
    "event_step_mean",
    "triads",
    "x_mean_vars",
    "mean_vars_smpl",
    "last_community_count",
    "last_community_sizes",
    "last_opinion_peak_count",
]


@dataclass(frozen=True)
class ModeConfig(AnalysisConfig):
    name: str = ""
    scenarios: Callable[[], list[ScenarioMetadata]] | None = None
    skip_exist: Callable[[ScenarioStatistics | None], bool] = statistics_complete


MODE_CONFIGS: dict[str, ModeConfig] = {
    "epsilon": ModeConfig(
        name="epsilon",
        scenarios=partial(cfg.generate_tasks, "confidence_boundary"),
        common_stats=EPS_COMMON_STATS,
        opinion_peak_distance=50,
        skip_exist=statistics_with_peaks_complete,
        include_backdrop=False,
    ),
    "gradation": ModeConfig(
        name="gradation",
        scenarios=partial(cfg.generate_tasks, "main_scan"),
        common_stats=GRAD_COMMON_STATS,
        opinion_peak_distance=50,
        skip_exist=statistics_complete,
        include_backdrop=True,
    ),
    "replicate": ModeConfig(
        name="replicate",
        scenarios=partial(cfg.generate_tasks, "closure_comparison"),
        common_stats=REP_COMMON_STATS,
        opinion_peak_distance=50,
        skip_exist=statistics_with_peaks_complete,
        include_backdrop=False,
    ),
}


def get_statistics_for_mode(metadata, raw_root, origin, previous, mode, *, config=None, **options):
    """Bind one declared paper mode to the shared record computation."""
    return get_statistics(metadata, raw_root, origin, previous, config=config or MODE_CONFIGS[mode], **options)


STATISTICS = TaskRegistry(MODE_CONFIGS)


def get_mode_names() -> list[str]:
    return sorted(STATISTICS.names)


def run_mode(
    mode: str,
    instance_name: str | None,
    concurrency: int,
    *,
    database=None,
    limit=None,
    force=False,
    include_pathway_probe=False,
    plan_only=False,
    raw_root=None,
    origin=None,
    endpoint_complement=True,
    task_names=None,
    metadata_source="record",
    design=None,
    opinion_peak_distance=50,
    leiden_seed=20261130,
):
    validate_concurrency(concurrency)
    if mode not in MODE_CONFIGS:
        valid = ", ".join(get_mode_names())
        raise ValueError(f"Unsupported mode: {mode}. expected one of: {valid}")

    if opinion_peak_distance not in (20, 50):
        raise ValueError("opinion_peak_distance must select primary 50 or explicit sensitivity 20")
    if type(leiden_seed) is not int or not 0 <= leiden_seed <= 2**31 - 1:
        raise ValueError("leiden_seed must be an integer in [0, 2**31-1]")
    stats_db_path = str(database or statistics_database())

    if raw_root is None and instance_name is None:
        raise ValueError("provide an instance_name or --raw-root")
    scenario_base_path = str(Path(raw_root).resolve() if raw_root else workspace_dir(instance_name))
    if not os.path.isdir(scenario_base_path) and not plan_only:
        raise FileNotFoundError(scenario_base_path)

    c.set_state(active_threshold=0.98, min_inactive_value=0.75, endpoint_complement=endpoint_complement)

    mode_config = replace(STATISTICS.select(mode)[0], opinion_peak_distance=opinion_peak_distance,
                          leiden_seed=leiden_seed)
    default_design = {"epsilon": "confidence_boundary", "gradation": "main_scan", "replicate": "closure_comparison"}[mode]
    design = design or default_design
    declared_design = cfg.TASKS.select(design)[0]
    if declared_design.statistics_mode != mode:
        raise ValueError(f"design {design} does not belong to statistics mode {mode}")
    mode_config = replace(mode_config, scenarios=partial(cfg.generate_tasks, design))
    get_statistics = partial(
        get_statistics_for_mode,
        mode=mode,
        config=mode_config,
        include_pathway_probe=include_pathway_probe,
        endpoint_complement=endpoint_complement,
        metadata_source=metadata_source,
        probe_binary=SMP_PROBE_BINARY.resolve() if include_pathway_probe else None,
    )
    scenarios = mode_config.scenarios()
    if task_names is not None:
        requested = set(task_names)
        available = {metadata.UniqueName for metadata in scenarios}
        if not requested or requested - available:
            raise ValueError(f"unknown or empty task selection: {sorted(requested - available)}")
        scenarios = [metadata for metadata in scenarios if metadata.UniqueName in requested]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        scenarios = scenarios[:limit]
    if plan_only:
        return PlanSummary(mode, stats_db_path, scenario_base_path, len(scenarios),
                           os.path.isdir(scenario_base_path), METRIC_REVISION,
                           include_pathway_probe, endpoint_complement, metadata_source, tuple(scenarios),
                           design=design, opinion_peak_distance=opinion_peak_distance, leiden_seed=leiden_seed)

    if raw_root is not None and not origin:
        raise ValueError("an explicit stable origin is required with raw_root; filesystem paths are not batch identities")
    return analyze_statistics(
        get_statistics,
        scenario_base_path,
        stats_db_path,
        origin or resolve_instance_name(instance_name),
        scenarios,
        mode=mode,
        protocol=AnalysisOptions(
            common_statistics=tuple(mode_config.common_stats), metric_revision=METRIC_REVISION,
            endpoint_complement=endpoint_complement, metadata_source=metadata_source,
            first_passage=FirstPassage(OBSERVATION_INTERVAL, SEPARATION_THRESHOLD, EXCESS_THRESHOLD)
            if include_pathway_probe else None,
            opinion_peak_distance=mode_config.opinion_peak_distance, leiden_seed=mode_config.leiden_seed,
            probe_binary=str(SMP_PROBE_BINARY.resolve()) if include_pathway_probe else None, active_threshold=.98,
            min_inactive_value=.75, extra_statistics="backdrop" if mode_config.include_backdrop else "none",
            skip_existing=mode_config.skip_exist.__name__,
        ),
        ignore_exist=False,
        is_complete=mode_config.skip_exist,
        concurrency=concurrency,
        force=force,
    )
