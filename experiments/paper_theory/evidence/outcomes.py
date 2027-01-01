"""Near-consensus events and finite-window distributions from actual account paths.

Sparse observations of a declared bounded monotone path produce interval times.
Nonmonotone paths require every opportunity to be observed. Missing/failed runs are
not censored outcomes. No independent-censoring assumption or KM estimate is
silently applied to state-triggered early stops.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from math import isfinite, sqrt
from pathlib import Path

import numpy as np

SCHEMA = "finite-account-outcomes-v1"
BOUND_CHECK_ABSOLUTE_TOLERANCE = float(32 * np.finfo(float).eps)


@dataclass(frozen=True)
class OutcomeProtocol:
    """Times are in declared scaled tau units; strict diameter < delta is frozen."""

    horizon: float
    delta: float = 1e-4
    epsilon: float = 0.4
    bounded_convex_updates: bool = False
    every_opportunity_observed: bool = False

    def validate(self):
        if not all(isfinite(x) for x in (self.horizon, self.delta, self.epsilon)) or not (
            self.horizon > 0 and 0 < self.delta < self.epsilon <= 2
        ):
            raise ValueError("positive finite horizon and 0 < delta < epsilon <= 2 required")
        if not isinstance(self.bounded_convex_updates, bool) or not isinstance(self.every_opportunity_observed, bool):
            raise ValueError("outcome observation-contract flags must be booleans")
        if not self.bounded_convex_updates and not self.every_opportunity_observed:
            raise ValueError("first-passage times require every opportunity or an explicitly bounded monotone update contract; sparse nonmonotone samples cannot bound a true first event")


def _validate_bounded_path(minimum, maximum, gaps, protocol):
    """Check necessary consequences of the explicitly declared model contract.

    The fixed 32-epsilon allowance checks arithmetic consistency only. It does
    not change either strict event threshold or the confidence acceptance set.
    """
    if not protocol.bounded_convex_updates:
        return
    diameter = maximum - minimum
    atol = BOUND_CHECK_ABSOLUTE_TOLERANCE
    if np.any(np.diff(diameter) > atol):
        raise ValueError("bounded path diameter increased beyond the fixed 32*float64-epsilon validation tolerance")
    if np.any(np.diff(minimum) < -atol) or np.any(np.diff(maximum) > atol):
        raise ValueError("bounded convex path left an earlier opinion hull beyond the fixed validation tolerance")
    if np.any(gaps > protocol.epsilon) and np.any(diameter < protocol.delta):
        raise ValueError("separation certificate conflicts with consensus on a bounded confidence path")


def observe(times, opinions, protocol, *, initial, process, terminal_reason="administrative_horizon"):
    """Classify a single full-account path, retaining observed event intervals."""
    protocol.validate()
    t = np.asarray(times, dtype=float)
    x = np.asarray(opinions, dtype=float)
    if t.ndim != 1 or not len(t) or t[0] != 0 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("strictly increasing observation times beginning at zero required")
    if x.ndim != 2 or x.shape[0] != len(t) or x.shape[1] == 0 or not np.isfinite(x).all() or np.any(abs(x) > 1):
        raise ValueError("each observation must contain all actual account opinions in [-1,1]")
    if t[-1] > protocol.horizon + 1e-10:
        raise ValueError("path extends beyond declared administrative horizon")
    if terminal_reason not in ("administrative_horizon", "state_stop", "interrupted", "failed"):
        raise ValueError("unknown terminal reason")
    diameter = np.ptp(x, axis=1)
    gaps = np.max(np.diff(np.sort(x, axis=1), axis=1), axis=1) if x.shape[1] > 1 else np.zeros(len(t))
    _validate_bounded_path(np.min(x, axis=1), np.max(x, axis=1), gaps, protocol)
    event = np.flatnonzero(diameter < protocol.delta)
    separation = np.flatnonzero(gaps > protocol.epsilon) if protocol.bounded_convex_updates else np.array([], dtype=int)
    result = {"schema": SCHEMA, "protocol": asdict(protocol), "initial": str(initial), "process": str(process),
              "censor_time": float(t[-1]), "terminal_reason": terminal_reason, "last_diameter": float(diameter[-1]),
              "last_variance": float(np.var(x[-1])), "largest_gap": float(gaps[-1]),
              "variance_below_1e8": bool(np.var(x[-1]) < 1e-8), "variance_below_1e6": bool(np.var(x[-1]) < 1e-6),
              "variance_below_1e4": bool(np.var(x[-1]) < 1e-4), "event": False,
              "event_time_lower": None, "event_time_upper": None, "separation_time_upper": None}
    if terminal_reason == "failed":
        result["status"] = "failed"
    elif len(event):
        i = int(event[0])
        exact = i == 0 or protocol.every_opportunity_observed
        result.update(event=True, status="consensus_exact" if exact else "consensus_interval",
                      event_time_lower=float(t[i] if exact else t[i - 1]), event_time_upper=float(t[i]))
    elif len(separation):
        result.update(status="certified_separation", separation_time_upper=float(t[int(separation[0])]))
    elif terminal_reason == "administrative_horizon" and np.isclose(t[-1], protocol.horizon, atol=1e-10, rtol=0):
        result["status"] = "administrative_censor"
    else:
        result["status"] = "incomplete"
    return result


def _bounds(row, cutoff):
    """Identification bounds for 1[T<=cutoff] and min(T,cutoff)."""
    if row["event"]:
        lo, hi = row["event_time_lower"], row["event_time_upper"]
        return float(hi <= cutoff), float(lo < cutoff or hi <= cutoff), min(lo, cutoff), min(hi, cutoff)
    if row["status"] == "certified_separation" or row["censor_time"] >= cutoff:
        return 0.0, 0.0, cutoff, cutoff
    return 0.0, 1.0, min(row["censor_time"], cutoff), cutoff


def _wilson(successes, n):
    z = 1.959963984540054
    p = successes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, center - radius), min(1.0, center + radius)]


def summarize(rows, *, cutoff=None):
    """Equal-weight initial states; process repeats estimate conditional laws."""
    rows = list(rows)
    if not rows:
        raise ValueError("at least one declared outcome required")
    if len({json.dumps(r["protocol"], sort_keys=True) for r in rows}) != 1:
        raise ValueError("outcome protocols differ; do not pool different events/horizons/models")
    protocol = OutcomeProtocol(**rows[0]["protocol"])
    protocol.validate()
    cutoff = protocol.horizon if cutoff is None else cutoff
    if not isfinite(cutoff) or not 0 < cutoff <= protocol.horizon:
        raise ValueError("cutoff must lie in the declared observation window")
    groups = defaultdict(list)
    for row in rows:
        groups[row["initial"]].append(row)
    conditional = []
    for initial, members in sorted(groups.items()):
        if len({r["process"] for r in members}) != len(members):
            raise ValueError("duplicate process identity within an initial state")
        valid = [r for r in members if r["status"] != "failed"]
        result = {"initial": initial, "planned_processes": len(members), "valid_processes": len(valid),
                  "failed_processes": len(members) - len(valid), "incomplete_processes": sum(r["status"] == "incomplete" for r in valid),
                  "separated_processes": sum(r["status"] == "certified_separation" for r in valid)}
        if valid:
            a = np.array([_bounds(r, cutoff) for r in valid])
            result.update(probability_lower=float(a[:, 0].mean()), probability_upper=float(a[:, 1].mean()),
                          restricted_mean_lower=float(a[:, 2].mean()), restricted_mean_upper=float(a[:, 3].mean()))
            result["conditional_binomial_95_interval"] = _wilson(int(a[:, 0].sum()), len(valid)) if np.array_equal(a[:, 0], a[:, 1]) else None
            valid_sum = a.sum(0)
        else:
            valid_sum = np.zeros(4)
        failures = len(members) - len(valid)
        result["failure_missing_sensitivity"] = {
            "probability_lower": float(valid_sum[0] / len(members)),
            "probability_upper": float((valid_sum[1] + failures) / len(members)),
            "restricted_mean_lower": float(valid_sum[2] / len(members)),
            "restricted_mean_upper": float((valid_sum[3] + failures * cutoff) / len(members)),
        }
        conditional.append(result)
    usable = [r for r in conditional if r["valid_processes"]]
    pooled = {k: float(np.mean([r[k] for r in usable])) if usable and len(usable) == len(conditional) else None
              for k in ("probability_lower", "probability_upper", "restricted_mean_lower", "restricted_mean_upper")}
    failure_bounds = {k: float(np.mean([r["failure_missing_sensitivity"][k] for r in conditional]))
                      for k in ("probability_lower", "probability_upper", "restricted_mean_lower", "restricted_mean_upper")}
    event_intervals = [{k: r[k] for k in ("initial", "process", "event_time_lower", "event_time_upper")} for r in rows if r["event"]]
    return {"schema": SCHEMA, "protocol": asdict(protocol), "cutoff_tau": cutoff, "conditional": conditional,
            "equal_initial_weight": pooled, "initials_without_valid_processes": sum(not r["valid_processes"] for r in conditional),
            "valid_outcome_denominator": "conditional probabilities use valid processes; no reweighting away from an initial with zero valid processes",
            "all_planned_initials_failure_missing_sensitivity": failure_bounds,
            "complete_process_coverage": all(r["failed_processes"] == 0 for r in conditional),
            "observed_consensus_intervals": event_intervals,
            "bounded_path_validation_absolute_tolerance": BOUND_CHECK_ABSOLUTE_TOLERANCE,
            "event_threshold_rule": "strict diameter<delta and strict all-account gap>epsilon; validation tolerance does not relax these comparisons",
            "interpretation": "empirical finite-window law with interval/censor identification bounds; conditional Wilson intervals require independent process repetitions; no KM or mean-of-merged-only estimate"}


def from_micro_result(result, *, epsilon, initial, process):
    """Read authenticated all-account extrema, recorded directly each opportunity.

    Maximal sorted gaps come from all accounts in Go; they are never inferred
    from just the two extrema, a CDF, cell masses or peak locations.
    """
    outcome = result["outcome"]
    protocol = OutcomeProtocol(horizon=outcome["horizon_tau"], delta=outcome["protocol"]["diameter_tolerance"],
                               epsilon=epsilon, bounded_convex_updates=True,
                               every_opportunity_observed=True)
    protocol.validate()
    if outcome["protocol"]["schema"] != SCHEMA or outcome["terminal_reason"] != "administrative_horizon":
        raise ValueError("unsupported microscopic outcome contract")
    values = outcome["extrema"]
    if len(values) < 2 or [r["step"] for r in values] != list(range(len(values))):
        raise ValueError("microscopic outcomes must observe every opportunity beginning at zero")
    for r in values:
        if not all(isfinite(r[k]) for k in ("minimum", "maximum", "diameter", "tau", "largest_gap")) or not (
            -1 <= r["minimum"] <= r["maximum"] <= 1 and 0 <= r["largest_gap"] <= r["diameter"] + BOUND_CHECK_ABSOLUTE_TOLERANCE
        ) or not np.isclose(r["diameter"], r["maximum"] - r["minimum"], atol=1e-14, rtol=0):
            raise ValueError("invalid all-account extrema")
    tau = np.array([r["tau"] for r in values])
    if tau[0] != 0 or np.any(np.diff(tau) <= 0) or not np.isclose(tau[-1], protocol.horizon, atol=1e-10, rtol=0):
        raise ValueError("microscopic outcome horizon/grid differs")
    expected_tau = np.arange(len(values)) * (protocol.horizon / (len(values) - 1))
    if not np.allclose(tau, expected_tau, atol=BOUND_CHECK_ABSOLUTE_TOLERANCE * max(1., protocol.horizon), rtol=0) or any(r["time"] != r["step"] for r in values):
        raise ValueError("microscopic every-opportunity physical/scaled clock differs")
    certify = outcome["protocol"]["certify_separation"]
    if not isinstance(certify, bool) or (not certify and any(r["largest_gap"] != 0 for r in values)):
        raise ValueError("microscopic separation recording contract differs")
    _validate_bounded_path(np.array([r["minimum"] for r in values]), np.array([r["maximum"] for r in values]),
                           np.array([r["largest_gap"] for r in values]), protocol)
    consensus = [r for r in values if r["diameter"] < protocol.delta]
    separation = [r for r in values if r["largest_gap"] > epsilon] if certify else []
    expected_consensus = consensus[0]["step"] if consensus else None
    expected_separation = separation[0]["step"] if separation else None
    if outcome["consensus_step"] != expected_consensus or outcome["separation_step"] != expected_separation:
        raise ValueError("first-event metadata differs from directly recorded extrema")
    final = values[-1]
    variance = outcome["terminal_variance"]
    if not isfinite(variance) or variance < 0:
        raise ValueError("invalid terminal variance")
    row = {"schema": SCHEMA, "protocol": asdict(protocol), "initial": str(initial), "process": str(process),
           "censor_time": float(tau[-1]), "terminal_reason": "administrative_horizon", "last_diameter": final["diameter"],
           "last_variance": variance, "largest_gap": final["largest_gap"],
           "variance_below_1e8": variance < 1e-8, "variance_below_1e6": variance < 1e-6, "variance_below_1e4": variance < 1e-4,
           "event": bool(consensus), "event_time_lower": consensus[0]["tau"] if consensus else None,
           "event_time_upper": consensus[0]["tau"] if consensus else None,
           "separation_time_upper": separation[0]["tau"] if separation else None,
           "status": "consensus_exact" if consensus else ("certified_separation" if separation else "administrative_censor")}
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="JSON with protocol and paths containing times, opinions, initial, process, terminal_reason")
    p.add_argument("--output", type=Path)
    p.add_argument("--cutoff", type=float)
    a = p.parse_args(argv)
    data = json.loads(a.input.read_text(encoding="utf-8"))
    protocol = OutcomeProtocol(**data["protocol"])
    rows = [observe(protocol=protocol, **path) for path in data["paths"]]
    result = {"outcomes": rows, "summary": summarize(rows, cutoff=a.cutoff)}
    if a.output:
        from common.io.json import atomic_json

        atomic_json(a.output, result)
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
