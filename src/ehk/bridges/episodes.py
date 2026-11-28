"""Windowed qualification persistence with explicit onset and censoring.

The primary survival population contains known 0->1 entries in the requested
window. Initial-present and unknown-recovered episodes provide residual-life
observations only. They cannot recover a missing birth time and are never
pooled into the known-onset lifetime estimator.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
import math

from common.survival import SurvivalObservation, product_limit

from .statistics import Profile, integer
from .types import (
    BridgeRow, Channel, EpisodeObservation, Scope, SurvivalCurveRow,
    SurvivalSummary, Weighting, WindowAnalysis,
)


def summarize_episodes(
    observations: Iterable[EpisodeObservation], *, taus: Iterable[float] = (8, 16, 32),
    weighting: Weighting = "holder",
) -> tuple[list[SurvivalSummary], list[SurvivalCurveRow]]:
    """Give holders equal weight, optionally retaining episode-equal sensitivity."""
    if weighting not in ("holder", "episode"):
        raise ValueError("weighting must be holder or episode")
    rows = tuple(observations)
    for row in rows:
        if (type(row.holder) is not int or row.holder < 0 or type(row.duration) is not int
                or row.duration < 0 or type(row.event) is not bool or type(row.left_censored) is not bool):
            raise ValueError("episodes require nonnegative integer holders/durations and bool censoring")
    by_holder = Counter(row.holder for row in rows)
    weighted = tuple(SurvivalObservation(
        float(row.duration), row.event, 1 / by_holder[row.holder] if weighting == "holder" else 1.0,
    ) for row in rows)
    estimate = product_limit(weighted)
    summaries: list[SurvivalSummary] = []
    for tau in taus:
        restricted = estimate.restricted_mean(tau)
        summaries.append(dict(
            tau=restricted.tau, rmst=restricted.value, status=restricted.status,
            lower=restricted.lower, upper=restricted.upper, support=restricted.support,
            n_episodes=len(rows), n_holders=len(by_holder), n_events=sum(row.event for row in rows),
            n_censored=sum(not row.event for row in rows),
            n_left_censored=sum(row.left_censored for row in rows), weighting=weighting,
        ))
    curves: list[SurvivalCurveRow] = []
    if rows:
        curves.append(dict(time=0.0, risk_weight=math.fsum(row.weight for row in weighted),
                           event_weight=0.0, censor_weight=0.0, survival=1.0))
        curves.extend(dict(time=point.time, risk_weight=point.risk_weight,
                           event_weight=point.event_weight, censor_weight=point.censor_weight,
                           survival=point.survival) for point in estimate.points)
    return summaries, curves


def _check_episode(row: BridgeRow, parent: BridgeRow) -> None:
    a, b = (integer(row[field], field) for field in ("observed_start", "observation_end"))
    integer(row["holder"], "holder")
    left, right = row["left_censored"], row["right_censored"]
    if type(left) is not bool or type(right) is not bool:
        raise ValueError("episode censoring flags must be booleans")
    if not parent["start"] <= a <= b <= parent["end"]:
        raise ValueError("episode lies outside its original epoch")
    if (left and row["start"] is not None or not left and row["start"] != a
            or right and row["end"] is not None or not right and row["end"] != b):
        raise ValueError("episode boundaries contradict censoring flags")


def analyze_window(
    store, channel: Channel, start: int, end: int, *, scope: Scope = "union",
    epoch: int | None = None, group_ids=None, side: int | None = None,
    taus: Iterable[float] = (8, 16, 32), weighting: Weighting = "holder",
) -> WindowAnalysis:
    """Analyze one original reference epoch without reconstructing raw records.

    Risks integrate [start,end); transitions use (start,end]. A real loss at
    end is observed, while a qualification entry exactly at end has no future
    exposure and is excluded from survival. Empty epochs remain empty rather
    than being replaced with later, longer reference domains.
    """
    start, end = integer(start, "window start"), integer(end, "window end")
    if end < start:
        raise ValueError("window end precedes its start")
    taus = tuple(taus)
    profile = Profile.from_store(store, channel, scope=scope, epoch=epoch,
                                 group_ids=group_ids, side=side)
    if len(profile.summaries) > 1:
        raise ValueError("episode persistence requires exactly one selected reference epoch")
    window = profile.window(start, end)
    window.update(channel=channel, scope=scope, side=side,
                  status="no_core_pair" if not profile.summaries else
                         "no_exposure" if not window["observed_native_rounds"] else "observed")
    filters = dict(channel=channel, scope=scope, epoch=epoch, group_ids=group_ids, side=side)
    # Calling episodes even for an empty window checks product availability.
    native_episodes = store.episodes(**filters)
    parent = profile.summaries[0] if profile.summaries else None
    known: list[EpisodeObservation] = []
    residual: list[EpisodeObservation] = []
    reasons: Counter[str] = Counter()
    censor_reasons: Counter[str] = Counter()
    residual_origins: Counter[str] = Counter()
    entries: dict[tuple[int, int], str] = {}
    if store.has_product("events"):
        for event in store.events(**filters):
            if event["type"] in ("formation", "regeneration", "initial_present"):
                entries[event["holder"], event["step"]] = event["type"]
    clipped_active = 0
    excluded_boundary = 0
    seen_intervals: dict[int, list[tuple[int, int]]] = {}
    previously_active: set[int] = set()
    last_observed_start: dict[int, int] = {}
    for row in native_episodes:
        if parent is None:
            raise ValueError("episode has no selected parent epoch")
        _check_episode(row, parent)
        if row["holder"] >= profile.population:
            raise ValueError("episode holder exceeds population")
        observed_start, observed_end = row["observed_start"], row["observation_end"]
        holder = row["holder"]
        if observed_start < last_observed_start.get(holder, -1):
            raise ValueError("holder episodes are not ordered within their reference epoch")
        last_observed_start[holder] = observed_start
        inferred_entry = ("initial_present" if row["left_censored"] else
                          "regeneration" if holder in previously_active else "formation")
        previously_active.add(holder)
        explicit_entry = entries.get((holder, observed_start))
        if explicit_entry is not None and explicit_entry != inferred_entry:
            raise ValueError("episode entry history contradicts the selected events")
        if observed_start >= end or observed_end <= start or end == start:
            if observed_start == end:
                excluded_boundary += 1
            continue
        clipped_start, clipped_end = max(start, observed_start), min(end, observed_end)
        if clipped_end < clipped_start:
            continue
        duration = clipped_end - clipped_start
        clipped_active += duration
        if duration:
            seen_intervals.setdefault(row["holder"], []).append((clipped_start, clipped_end))
        onset_known = not row["left_censored"] and start <= observed_start < end
        failure = not row["right_censored"] and observed_end <= end
        reason = str(row.get("reason") or "unspecified") if observed_end <= end else "analysis_horizon"
        entry = inferred_entry
        observation = EpisodeObservation(row["holder"], duration, failure, not onset_known, reason, entry)
        (known if onset_known else residual).append(observation)
        reasons[reason if not failure else "qualification_lost"] += 1
        if not failure:
            censor_reasons[reason] += 1
        if not onset_known:
            residual_origins[("window_left_boundary" if not row["left_censored"] else
                              "initial_present" if observed_start == parent["start"] else
                              "unknown_recovery")] += 1
    for intervals in seen_intervals.values():
        intervals.sort()
        if any(right[0] < left[1] for left, right in zip(intervals, intervals[1:])):
            raise ValueError("holder has overlapping episodes within one reference epoch")
    if clipped_active != window["active_holder_rounds"]:
        raise ValueError("episode integral differs from aggregate active-holder exposure")
    survival, curves = summarize_episodes(known, taus=taus, weighting=weighting)
    residual_survival, residual_curves = summarize_episodes(residual, taus=taus, weighting=weighting)
    entry_survival: dict[str, list[SurvivalSummary]] = {}
    entry_curves: dict[str, list[SurvivalCurveRow]] = {}
    for entry in ("formation", "regeneration"):
        entry_survival[entry], entry_curves[entry] = summarize_episodes(
            (row for row in known if row.entry == entry), taus=taus, weighting=weighting)
    return dict(window=window, survival=survival, curves=curves,
                residual_survival=residual_survival, residual_curves=residual_curves,
                entry_survival=entry_survival, entry_curves=entry_curves,
                episodes=dict(
                    n_known_onset=len(known), n_left_censored=len(residual),
                    n_holders_known=len({row.holder for row in known}),
                    n_holders_residual=len({row.holder for row in residual}),
                    n_excluded_boundary=excluded_boundary, active_holder_rounds=clipped_active,
                    censor_reasons=dict(censor_reasons), termination_reasons=dict(reasons),
                    residual_origin_counts=dict(residual_origins),
                    entry_counts=dict(Counter(row.entry for row in known)),
                ))
