"""Exact bridge statistics from selected aggregate collection products.

An interval row integrates the *preceding* state on [interval_start,
interval_end); events belong to ``step`` in the row's original epoch.  Keeping
the two clocks separate is essential when an old epoch closes and another
opens at the same simulation step.  Windows never restart holder histories.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
import math

from .types import BridgeRow, Channel, Scope


CHANNELS: tuple[Channel, ...] = ("U", "O", "P", "S")
EVENT_FIELDS = {"formation": "formations", "loss": "losses", "regeneration": "regenerations"}
RISK_FIELDS = {"formation": "never_seen_holder_rounds", "loss": "active_holder_rounds",
               "regeneration": "seen_inactive_holder_rounds"}
EXPOSURES = ("active_holder_rounds", "known_holder_rounds", "never_seen_holder_rounds",
             "seen_inactive_holder_rounds", "unknown_holder_rounds")
COUNTS = ("initial_present", "formations", "losses", "regenerations", "conversions", "censored_episodes")


def integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def ratio(numerator, denominator, scale=1000.):
    return scale * numerator / denominator if denominator else None


def native_edges(terminal, bins=25):
    """The established integer, geometrically spaced native-time bins."""
    terminal = integer(terminal, "source terminal")
    bins = integer(bins, "native bins")
    if not bins:
        raise ValueError("native bins must be positive")
    if not terminal:
        return [0, 1]
    # numpy.geomspace has platform-dependent last-bit differences near exact
    # integers. The only exact endpoint here is supplied explicitly.
    import numpy as np
    return sorted({0, 1, terminal,
                   *(min(terminal, int(math.ceil(v))) for v in np.geomspace(1, terminal, bins + 1))})


def bin_bounds(edges, *, normalized=False, terminal=None):
    edges = list(edges)
    if len(edges) < 2:
        raise ValueError("at least one bin is required")
    if normalized:
        terminal = integer(terminal, "normalization terminal")
        if not terminal or edges != list(range(len(edges))):
            raise ValueError("normalized bins require positive T and integer bin indices")
        return [index * terminal // (len(edges)-1) for index in edges]
    bounds = [integer(v, "bin edge") for v in edges]
    if any(b <= a for a, b in zip(bounds, bounds[1:])):
        raise ValueError("native bin edges must increase")
    return bounds


def _domain(record):
    return tuple(record.get("group_ids", (0, 0))), integer(record["epoch"], "epoch")


def _interval_part(row, start, end, field):
    """Clip an integral without inventing values within an observed gap."""
    left, right = row["interval_start"], row["interval_end"]
    overlap = max(0, min(end, right)-max(start, left))
    value = integer(row[field], field)
    if not overlap:
        return 0
    if overlap == right-left:
        return value
    # Dense collection produces unit intervals. A larger explicitly constant
    # interval can also be split exactly; fractional reconstructions are not
    # silently rounded or interpolated.
    if value % (right-left):
        raise ValueError("cannot split a nonconstant aggregate interval exactly")
    return value // (right-left) * overlap


@dataclass(frozen=True)
class Profile:
    channel: Channel
    population: int
    terminal: int
    summaries: tuple[BridgeRow, ...]
    series: tuple[BridgeRow, ...]

    @classmethod
    def from_store(cls, store, channel: Channel = "U", *, scope: Scope = "union", epoch=None,
                   group_ids=None, side=None):
        if channel not in CHANNELS:
            raise ValueError("channel must be U, O, P or S")
        if scope not in ("union", "pair"):
            raise ValueError("scope must be union or pair")
        if scope == "union" and side is not None:
            raise ValueError("union statistics do not have directional sides")
        filters = dict(channel=channel, scope=scope, epoch=epoch, group_ids=group_ids, side=side)
        summaries = tuple(dict(row) for row in store.summaries(**filters))
        if scope == "pair" and len({tuple(row["group_ids"]) for row in summaries}) > 1:
            raise ValueError("select one pair; pair histories must not be summed as union statistics")
        series = tuple(dict(row) for row in store.series(**filters))
        profile = cls(channel, integer(store.population, "population"),
                      integer(store.source_max_step, "source terminal"), summaries, series)
        profile.validate()
        return profile

    def validate(self):
        """Check selected aggregates against independent epoch totals."""
        domains = {}
        intervals = []
        for summary in self.summaries:
            domain = _domain(summary)
            start, end = integer(summary["start"], "epoch start"), integer(summary["end"], "epoch end")
            if domain in domains or end < start:
                raise ValueError("invalid or repeated epoch summary")
            domains[domain] = summary
            intervals.append((start, end))
        intervals.sort()
        if any(b[0] < a[1] for a, b in zip(intervals, intervals[1:])):
            raise ValueError("selected epoch intervals overlap")
        totals: dict[tuple[tuple[int, ...], int], dict[str, int]] = defaultdict(lambda: defaultdict(int))
        interval_rows = defaultdict(list)
        for row in self.series:
            domain = _domain(row)
            if domain not in domains:
                raise ValueError("aggregate series has no epoch summary")
            summary = domains[domain]
            left, right, step = (integer(row[k], k) for k in ("interval_start", "interval_end", "step"))
            if not summary["start"] <= left <= right <= summary["end"] or step < right:
                raise ValueError("aggregate interval falls outside its epoch")
            if integer(row["population"], "series population") != self.population:
                raise ValueError("aggregate population differs from run metadata")
            dt = right-left
            if dt:
                interval_rows[domain].append((left, right))
            totals[domain]["duration"] += dt
            for field in EXPOSURES:
                totals[domain][field] += integer(row[field], field)
            for field in COUNTS:
                totals[domain][field] += integer(row[field], field)
            if (row["active_holder_rounds"] + row["never_seen_holder_rounds"]
                    + row["seen_inactive_holder_rounds"] != row["known_holder_rounds"]
                    or row["known_holder_rounds"] + row["unknown_holder_rounds"] != self.population*dt):
                raise ValueError("aggregate risk exposure partition failed")
            for event, field in EVENT_FIELDS.items():
                count = row[field]
                uncertain = integer(row["uncertain_" + field], "uncertain " + event)
                if uncertain > count:
                    raise ValueError("uncertain event count exceeds total")
                if count and not summary["start"] < step <= summary["end"]:
                    raise ValueError("counted event is outside epoch transitions")
        for domain, summary in domains.items():
            rows = sorted(interval_rows[domain])
            if any(b[0] != a[1] for a, b in zip(rows, rows[1:])):
                raise ValueError("aggregate epoch intervals have gaps or overlap")
            values = totals[domain]
            duration = summary["end"]-summary["start"]
            if values["duration"] != duration:
                raise ValueError("aggregate duration differs from epoch summary")
            for field in COUNTS + EXPOSURES[:-1]:
                if values[field] != summary[field]:
                    raise ValueError("aggregate totals differ from epoch summary: " + field)
            if values["unknown_holder_rounds"] != self.population*duration-summary["known_holder_rounds"]:
                raise ValueError("aggregate unknown exposure differs from epoch summary")
        return dict(epochs=len(domains), rows=len(self.series),
                    duration=sum(s["end"]-s["start"] for s in self.summaries))

    def run_summary(self, identity=None):
        duration = sum(s["end"]-s["start"] for s in self.summaries)
        totals = {field:sum(s[field] for s in self.summaries) for field in COUNTS + EXPOSURES[:-1]}
        unknown = self.population*duration-totals["known_holder_rounds"]
        complete = unknown == 0
        result = dict(identity or {}, channel=self.channel, population=self.population,
                      record_terminal_t=self.terminal, observed_native_rounds=duration,
                      epochs=len(self.summaries), unknown_holder_rounds=unknown,
                      mean_count_complete=complete, eligible=bool(duration and complete),
                      mean_n_agents=totals["active_holder_rounds"]/duration if duration and complete else None,
                      mean_n_agents_lower=totals["active_holder_rounds"]/duration if duration else None,
                      mean_n_agents_upper=(totals["active_holder_rounds"]+unknown)/duration if duration else None,
                      plot_status="eligible" if duration and complete else "incomplete_channel" if unknown else "no_positive_union_rounds",
                      **totals)
        result["initial_active"] = totals["initial_present"]
        for event, field in EVENT_FIELDS.items():
            result[field + "_conditional_intensity_per1000"] = ratio(totals[field], totals[RISK_FIELDS[event]])
        return result

    def first_epoch(self):
        """Select the first epoch, including a zero-duration epoch if present."""
        if not self.summaries:
            return None
        summary = min(self.summaries, key=lambda row:(row["start"], row["epoch"]))
        domain = _domain(summary)
        return Profile(self.channel, self.population, self.terminal, (summary,),
                       tuple(row for row in self.series if _domain(row) == domain))

    def window(self, start, end):
        """Count transitions in (start,end], integrate original risks on [start,end)."""
        start, end = integer(start, "window start"), integer(end, "window end")
        if end < start:
            raise ValueError("window end precedes its start")
        result = dict(start=start, end=end, window_rounds=end-start, population=self.population,
                      observed_native_rounds=0, **{field:0 for field in COUNTS+EXPOSURES})
        for field in EVENT_FIELDS.values():
            result["uncertain_"+field] = 0
        for row in self.series:
            left, right = row["interval_start"], row["interval_end"]
            result["observed_native_rounds"] += max(0, min(end, right)-max(start, left))
            for field in EXPOSURES:
                result[field] += _interval_part(row, start, end, field)
            if start < row["step"] <= end:
                for field in COUNTS:
                    result[field] += row[field]
                for field in EVENT_FIELDS.values():
                    result["uncertain_"+field] += row["uncertain_"+field]
        W = result["observed_native_rounds"]
        complete = result["unknown_holder_rounds"] == 0
        result.update(known_complete=complete, mean_count=result["active_holder_rounds"]/W if W and complete else None,
                      mean_count_lower=result["active_holder_rounds"]/W if W else None,
                      mean_count_upper=(result["active_holder_rounds"]+result["unknown_holder_rounds"])/W if W else None)
        containing = [summary for summary in self.summaries if summary["start"] <= start < end <= summary["end"]]
        if len(containing) == 1:
            domain = _domain(containing[0])
            boundary = {}
            for row in self.series:
                if _domain(row) == domain and row["step"] in (start, end):
                    # The closing marker describes the old epoch's endpoint;
                    # it must never be replaced by a newly opened epoch there.
                    boundary[row["step"]] = row["active"]
            if set(boundary) == {start, end}:
                left, right = boundary[start], boundary[end]
                exits = sum(row["censored_episodes"] for row in self.series if _domain(row) == domain
                            and start < row["step"] <= end and not row.get("closing", False))
                residual = right-left-result["formations"]-result["regenerations"]+result["losses"]+exits-result["initial_present"]
                if residual:
                    raise ValueError("aggregate window stock/flow conservation failed")
                result.update(active_at_start=left, active_at_end=right,
                              left_censored_entries=result["initial_present"], signal_censored_exits=exits,
                              stock_net_change=right-left,
                              net_lifecycle_events=result["formations"]+result["regenerations"]-result["losses"],
                              stock_flow_residual=residual)
                result["right_censored_carry_out"] = sum(row["censored_episodes"] for row in self.series
                    if _domain(row) == domain and row["step"] == end and row.get("closing", False))
        for event, field in EVENT_FIELDS.items():
            result[field + "_per1000_rounds"] = ratio(result[field], W)
            result[field + "_unflagged_per1000_rounds"] = ratio(result[field]-result["uncertain_"+field], W)
            result[field + "_conditional_per1000"] = ratio(result[field], result[RISK_FIELDS[event]])
        return result

    def bins(self, edges, *, normalized=False):
        bounds = bin_bounds(edges, normalized=normalized, terminal=self.terminal)
        if self.summaries and (min(s["start"] for s in self.summaries) < bounds[0]
                               or max(s["end"] for s in self.summaries) > bounds[-1]):
            raise ValueError("bin domain does not cover union epochs")
        bins: list[BridgeRow] = [dict(exposure_native_rounds=0, n_events={k:0 for k in EVENT_FIELDS},
                     n_uncertain={k:0 for k in EVENT_FIELDS}, **{field:0 for field in EXPOSURES})
                for _ in range(len(bounds)-1)]
        for row in self.series:
            left, right = row["interval_start"], row["interval_end"]
            if right > left:
                begin = max(0, bisect_left(bounds, left+1)-1)
                finish = min(len(bins), bisect_left(bounds, right))
                for index in range(begin, finish):
                    a, b = bounds[index:index+2]
                    bins[index]["exposure_native_rounds"] += max(0, min(right, b)-max(left, a))
                    for field in EXPOSURES:
                        bins[index][field] += _interval_part(row, a, b, field)
            if any(row[field] for field in EVENT_FIELDS.values()):
                index = bisect_left(bounds, row["step"])-1
                if not 0 <= index < len(bins):
                    raise ValueError("counted event has no time bin")
                for event, field in EVENT_FIELDS.items():
                    bins[index]["n_events"][event] += row[field]
                    bins[index]["n_uncertain"][event] += row["uncertain_"+field]
        if sum(row["exposure_native_rounds"] for row in bins) != sum(s["end"]-s["start"] for s in self.summaries):
            raise ValueError("binned union exposure conservation failed")
        for event, field in EVENT_FIELDS.items():
            if sum(row["n_events"][event] for row in bins) != sum(s[field] for s in self.summaries):
                raise ValueError("binned event conservation failed: " + event)
        return bins


def aggregate_bins(rows, group_fields=("axis", "channel", "policy", "pathway", "p", "event", "bin")):
    """Keep run-level observations until equal-run and pooled estimates diverge."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[field] for field in group_fields)].append(row)
    output = []
    for key, group in sorted(grouped.items()):
        identities = [(row["dataset"], row["run_id"]) for row in group]
        if len(set(identities)) != len(identities):
            raise ValueError("a run contributes twice to one event bin")
        positive = [row for row in group if row["exposure_native_rounds"] > 0]
        exposure = sum(row["exposure_native_rounds"] for row in positive)
        events = sum(row["n_events"] for row in positive)
        output.append(dict(zip(group_fields, key), bin_left=group[0]["bin_left"], bin_right=group[0]["bin_right"],
                           n_contributing_runs=len(positive), n_eligible_runs=len(group),
                           exposure_native_rounds=exposure, n_events=events,
                           n_uncertain=sum(row["n_uncertain"] for row in positive),
                           mean_run_rate_per1000=sum(row["rate_per1000"] for row in positive)/len(positive) if positive else None,
                           pooled_rate_per1000=ratio(events, exposure)))
    return output
