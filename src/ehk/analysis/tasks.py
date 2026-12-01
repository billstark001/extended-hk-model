"""Typed microscopic statistics computation without paper designs or workspace policy."""

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ehk.domain import ScenarioMetadata, parse_metadata
from ehk.analysis.records import ScenarioStatistics
from ehk.metrics.protocol import METRIC_REVISION
from ehk.micro.observables import c


@dataclass(frozen=True)
class AnalysisConfig:
    common_stats: tuple[str, ...] | list[str]
    opinion_peak_distance: int = 50
    include_backdrop: bool = False
    leiden_seed: int = 20261130


def statistics_complete(row: ScenarioStatistics | None) -> bool:
    return (row is not None and row.complete and row.metric_revision == METRIC_REVISION
            and row.pathway_integral is not None and row.x_indices is not None)


def statistics_with_peaks_complete(row: ScenarioStatistics | None) -> bool:
    return statistics_complete(row) and row.last_opinion_peak_count is not None


def _populate_statistics(record: ScenarioStatistics, config: AnalysisConfig, include_probe: bool) -> None:
    selected = set(config.common_stats)
    if "step" in selected:
        record.step = c.total_steps
    if "active_step" in selected:
        record.active_step = c.active_step
    if "active_step_threshold" in selected:
        record.active_step_threshold = c.active_step_threshold
    if "g_index_mean_active" in selected:
        record.g_index_mean_active = c.g_index_mean_active
    if "x_indices" in selected:
        record.x_indices = c.x_indices
    if "h_index" in selected:
        record.h_index = c.h_index
    if "p_index" in selected:
        record.p_index = c.p_index
    if "g_index" in selected:
        record.g_index = c.g_index
    if "pathway_integral" in selected:
        record.pathway_integral = c.gradation_index_hp
    if "rho_edge" in selected:
        record.rho_edge = c.rho_edge
    if "rho_post" in selected:
        record.rho_post = c.rho_post
    if "event_count" in selected:
        record.event_count = c.event_step.size
    if "event_step_mean" in selected:
        record.event_step_mean = float(np.mean(c.event_step)) if c.event_step.size else None
    if "triads" in selected:
        record.triads = c.n_triads
    if "x_mean_vars" in selected:
        record.x_mean_vars = c.x_mean_vars
    if "mean_vars_smpl" in selected:
        record.mean_vars_smpl = c.mean_vars_smpl
    if "last_community_count" in selected:
        record.last_community_count = c.last_community_count
    if "last_community_sizes" in selected:
        record.last_community_sizes = c.last_community_sizes
    if "last_opinion_peak_count" in selected:
        record.last_opinion_peak_count = c.last_opinion_peak_count
    if config.include_backdrop:
        record.p_backdrop, record.h_backdrop, record.g_backdrop = c.p_backdrop, c.h_backdrop, c.g_backdrop
        record.opinion_diff_seg_mean, record.opinion_diff_seg_std = c.opinion_diff_seg_mean, c.opinion_diff_seg_std
    if include_probe:
        record.pathway_label, record.separation_step, record.segregation_step = c.pathway_label, c.separation_step, c.segregation_step


def get_statistics(
    scenario_metadata: ScenarioMetadata,
    scenario_base_path: str,
    origin: str,
    exist_stats: ScenarioStatistics | None,
    config: AnalysisConfig,
    active_threshold=0.98,
    min_inactive_value=0.75,
    include_pathway_probe=False,
    endpoint_complement=True,
    metadata_source="record",
    probe_binary=None,
):
    from smp_bindings import RawSimulationRecord

    scenario_name = scenario_metadata.UniqueName

    if not os.path.isdir(os.path.join(scenario_base_path, scenario_name)):
        return None
    metadata_path = Path(scenario_base_path) / scenario_name / "metadata.json"
    if metadata_source == "record":
        actual_metadata = parse_metadata(json.loads(metadata_path.read_text()))
        recorded_metadata = actual_metadata
    elif metadata_source == "original-design":
        if metadata_path.is_file():
            raise ValueError(f"persisted metadata exists; select --metadata-source record: {scenario_name}")
        # This is an explicit declaration of the historical experiment design,
        # never a claim that missing parameters or RNG seeds were recorded.
        actual_metadata = replace(scenario_metadata, AgentNumber=True, OpinionSum=True, RewiringEvent=True, PostEvent=True)
        recorded_metadata = None
    else:
        raise ValueError(f"unknown metadata source: {metadata_source}")
    if actual_metadata.UniqueName != scenario_name:
        raise ValueError(f"raw metadata scenario name differs: {scenario_name}")
    for key in ("HKParams", "NodeCount", "RecsysFactoryType", "PostRetainCount", "RecsysCount", "RecSysParams"):
        if (getattr(actual_metadata, key) is not None and getattr(scenario_metadata, key) is not None
                and getattr(actual_metadata, key) != getattr(scenario_metadata, key)):
            raise ValueError(f"raw metadata differs from requested {key}: {scenario_name}")
    scenario_record = RawSimulationRecord(scenario_base_path, actual_metadata)
    if not scenario_record.is_finished:
        return None
    if not scenario_record.is_sanitized:
        raise ValueError(f"raw record is missing required channels for {scenario_name}")

    with scenario_record:
        if actual_metadata.NodeCount is not None and actual_metadata.NodeCount != scenario_record.agents:
            raise ValueError(f"raw population differs from metadata: {scenario_name}")
        actual_metadata = replace(actual_metadata, NodeCount=scenario_record.agents)
        scenario_record.metadata = actual_metadata
        c.set_state(
            scenario_record=scenario_record,
            active_threshold=active_threshold,
            min_inactive_value=min_inactive_value,
            opinion_peak_distance=config.opinion_peak_distance,
            leiden_seed=config.leiden_seed,
            endpoint_complement=endpoint_complement,
        )
        if include_pathway_probe:
            if probe_binary is None:
                raise ValueError("probe_binary is required for native first-passage measurements")
            c.set_state(probe_binary=Path(probe_binary))

        hk_params = actual_metadata.HKParams
        record = ScenarioStatistics(
            name=scenario_name,
            origin=origin,
            metadata=actual_metadata,
            recorded_metadata=recorded_metadata,
            metadata_source=metadata_source,
            metadata_provenance=(
                "recorded metadata.json" if recorded_metadata is not None
                else "explicit original-paper design; parameters and collection settings not independently recorded in raw"
            ),
            requested_metadata=scenario_metadata,
            endpoint_complement=endpoint_complement,
            rng_provenance="recorded"
            if actual_metadata.RNG is not None or actual_metadata.RNGSeed is not None
            else "unavailable in raw metadata",
            tolerance=hk_params.Tolerance,
            decay=hk_params.Influence,
            rewiring=hk_params.RewiringRate,
            repost_rate=hk_params.RepostRate,
            recsys_type=actual_metadata.RecsysFactoryType,
            post_retain_count=actual_metadata.PostRetainCount,
        )
        _populate_statistics(record, config, include_pathway_probe)
        return record
