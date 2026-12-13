"""Native-support observations shared by every mesoscopic solver experiment."""

import json
from collections import defaultdict
from typing import Any

import numpy as np

from theory.release.ensemble import plateau_check

PHYSICAL = ("dynamics", "recommender", "steepness", "epsilon", "ratio", "alpha", "degree", "recommendations",
            "population", "opinion_tolerance", "bins", "quadrature", "dt", "horizon", "record_tau")
METHOD_FIELDS = ("moving_representation_version", "moving_supports_per_bin", "moving_hk_closure", "moving_structure_mode")
METHOD_KEYS = ("opinion_method", *METHOD_FIELDS)
DISPLAY_KDE: dict[str, Any] = {"bandwidth": .015, "grid_step": .001, "minimum_peak_distance": .03,
               "relative_prominences": [.01, .02, .05],
               "density_roundoff_relative": float(64 * np.finfo(float).eps),
               "boundary_rule": "Gaussian KDE on [-1-4h,1+4h], count peaks on physical [-1,1]; no reflection"}


def method_name(parameters):
    """Read the fixed-method default from sparse or nullable scientific tables."""
    method = parameters.get("opinion_method")
    return "measure" if method in (None, "") else method


def method_identity(parameters):
    """Identify the whole moving approximation; fixed grids ignore moving options."""
    method = method_name(parameters)
    return (method, *(parameters.get(name) if method == "measure_moving" else None for name in METHOD_FIELDS))


def method_metadata(parameters):
    method = method_name(parameters)
    return {"opinion_method": method,
            **{name: parameters.get(name, "") if method == "measure_moving" else "" for name in METHOD_FIELDS}}


def has_final(case):
    names = ("final_native_positions", "final_native_masses", "final_native_edge") \
        if case.get("opinion_method", "measure") == "measure_moving" else ("final_rho", "final_edge")
    return all(name in case for name in names)


def display_peaks(x, m):
    """Physical-bandwidth display peaks are separate from consensus events."""
    h, step = DISPLAY_KDE["bandwidth"], DISPLAY_KDE["grid_step"]
    grid = np.arange(-1 - 4 * h, 1 + 4 * h + step / 2, step)
    positive = m > 0
    if not np.any(positive):
        raise ValueError("display KDE requires positive measure mass")
    density = np.exp(-.5 * ((grid[:, None] - x[positive]) / h)**2) @ m[positive]
    density /= np.sqrt(2 * np.pi) * h * m.sum()
    return _density_peaks(grid, density)


def cell_display_peaks(masses, bins):
    """Convolve the recorded piecewise-uniform cell law, avoiding grid combs."""
    from scipy.special import ndtr  # type: ignore[import-untyped]

    masses = np.asarray(masses, dtype=float)
    if masses.shape != (bins,) or not np.isfinite(masses).all() or np.any(masses < 0) or masses.sum() <= 0:
        raise ValueError("cell peaks require a finite positive law on the declared grid")
    h, step = DISPLAY_KDE["bandwidth"], DISPLAY_KDE["grid_step"]
    grid = np.arange(-1 - 4 * h, 1 + 4 * h + step / 2, step)
    edges = np.linspace(-1, 1, bins + 1)
    heights = masses / ((2 / bins) * masses.sum())
    jumps = np.r_[heights[0], np.diff(heights), -heights[-1]]
    nonzero = jumps != 0
    density = ndtr((grid[:, None] - edges[nonzero]) / h) @ jumps[nonzero]
    density = np.maximum(density, 0)
    return _density_peaks(grid, density)


def _density_peaks(grid, density):
    from scipy.signal import find_peaks  # type: ignore[import-untyped]

    step = DISPLAY_KDE["grid_step"]
    # Roundoff can create multiple equal global maxima on a uniform plateau;
    # each then receives the whole plateau prominence in scipy.find_peaks.
    quantum = float(np.max(density)) * DISPLAY_KDE["density_roundoff_relative"]
    density = np.rint(density / quantum) * quantum
    result: dict[str, Any] = {}
    for prominence in DISPLAY_KDE["relative_prominences"]:
        indices, _ = find_peaks(density, distance=round(DISPLAY_KDE["minimum_peak_distance"] / step),
                                prominence=prominence * density.max())
        positions = grid[indices]
        positions = positions[(positions >= -1 - 1e-12) & (positions <= 1 + 1e-12)]
        name = f"{round(prominence * 100):02d}pct"
        result[f"display_peak_count_{name}"] = len(positions)
        result[f"display_peak_positions_{name}"] = json.dumps(positions.tolist())
    result["display_peak_class"] = "single_peak" if result["display_peak_count_02pct"] == 1 else "multiple_peaks"
    result["display_peak_sensitivity_consistent"] = len({result[f"display_peak_count_{p:02d}pct"] for p in (1, 2, 5)}) == 1
    result["display_single_peak_is_consensus_event"] = False
    return result


def compression_rows(cases):
    """One ledger per sampled opportunity; never sum it as an interval budget."""
    rows = []
    for case in cases:
        ledgers = case.get("snapshot_moving_ledgers")
        if ledgers is None and "snapshot_moving_ledgers_json" in case:
            ledgers = [json.loads(value) for value in case["snapshot_moving_ledgers_json"]]
        if ledgers is None:
            continue
        steps = case["snapshot_moving_ledger_steps"]
        if len(steps) != len(ledgers):
            raise ValueError("moving snapshot ledger steps and values disagree")
        for step, ledger in zip(steps, ledgers):
            row = {**{k: case[k] for k in PHYSICAL}, **method_metadata(case),
                   "initial_specification": case.get("initial_specification", "default"),
                   "request_specification": case.get("request_specification", "default"),
                   "id": case["source"].removesuffix(".npz"), "step": int(step),
                   "tau": float(step * case["dt"] * case["alpha"]), "interval_cumulative": False,
                   **{k: v for k, v in ledger.items() if isinstance(v, (int, float))}}
            for phase in ("before", "preclip", "postclip", "compressed"):
                row.update({f"{phase}_{k}": v for k, v in ledger.get(phase, {}).items()})
            rows.append(row)
    return rows


def actual_final(case):
    """Select native supports when available; the B projection is for display."""
    if case.get("opinion_method", "measure") == "measure_moving":
        x = np.asarray(case["final_native_positions"], dtype=float)
        m = np.asarray(case["final_native_masses"], dtype=float)
        edge = np.asarray(case["final_native_edge"], dtype=float)
    else:
        x = -1 + (np.arange(case["bins"]) + 0.5) * 2 / case["bins"]
        m = np.asarray(case["final_rho"], dtype=float)
        edge = np.asarray(case["final_edge"], dtype=float)
    if x.ndim != 1 or m.shape != x.shape or edge.size != len(x)**2:
        raise ValueError("final native support/mass/edge shapes disagree")
    if not all(np.isfinite(v).all() for v in (x, m, edge)) or np.any(m < 0) or np.any(edge < 0):
        raise ValueError("final state is not a finite positive measure")
    return x, m, edge.reshape(len(x), len(x))


def w1(x, m, y, n):
    """Exact 1D W1 of normalized finite measures, independent of display bins."""
    if abs(m.sum() - 1) > 1e-9 or abs(n.sum() - 1) > 1e-9:
        raise ValueError("W1 requires normalized probability measures")
    support = np.unique(np.r_[x[m > 0], y[n > 0]])
    if len(support) < 2:
        return 0.0
    a = np.array([m[x <= t].sum() for t in support[:-1]])
    b = np.array([n[y <= t].sum() for t in support[:-1]])
    return float(np.sum(abs(a - b) * np.diff(support)))


def tables(cases, protocol=None):
    from .peak_observations import case_terminal_peaks

    cases = list(cases)
    summaries, series = [], []
    for case in cases:
        md = {k: case[k] for k in PHYSICAL}
        md.update(method_metadata(case), id=case["source"].removesuffix(".npz"),
                  initial_specification=case.get("initial_specification", "default"),
                  request_specification=case.get("request_specification", "default"))
        observed = float(case["tau"][-1])
        checks = {name: plateau_check(case["tau"], case[name + "_energy"],
                  window=(protocol or {}).get("plateau_window_tau", 20.),
                  minimum_horizon=(protocol or {}).get("minimum_plateau_tau", 120.),
                  tolerance=(protocol or {}).get("plateau_relative_tolerance", 1e-4)) for name in ("node", "edge")}
        summary = {**md, "observed_horizon_tau": observed, "node_energy": float(case["node_energy"][-1]),
                          "edge_energy": float(case["edge_energy"][-1]),
                          "converged": bool(case["diagnostics"].get("converged", False)),
                          "energy_platform_status": "confirmed" if all(checks.values()) else "unresolved",
                          "state_platform_status": "confirmed_by_solver" if case["diagnostics"].get("converged", False) else "unresolved",
                          "node_energy_platform_confirmed": checks["node"], "edge_energy_platform_confirmed": checks["edge"],
                          "fixed_horizon_complete": bool(np.isclose(observed, case["horizon"], atol=1e-9, rtol=0)),
                          "stop_reason": case["diagnostics"].get("stop_reason", ""),
                          "final_state_status": "recorded" if has_final(case) else "not_recorded",
                          **case_terminal_peaks(case)}
        if has_final(case):
            x, m, edge = actual_final(case)
            mean = float(m @ x)
            summary.update(positive_supports=int(np.count_nonzero(m)), native_slots=len(x),
                           node_mass=float(m.sum()), edge_mass=float(edge.sum()),
                           source_marginal_max_error=float(np.max(abs(edge.sum(1) - case["degree"] * m))),
                           mean=mean, variance=float(m @ (x - mean)**2), edge_xy=float(x @ edge @ x),
                           **(display_peaks(x, m) if case.get("opinion_method", "measure") == "measure_moving"
                              else cell_display_peaks(m, case["bins"])))
        summaries.append(summary)
        for i, tau in enumerate(case["tau"]):
            series.append({**md, "tau": float(tau), "node_energy": float(case["node_energy"][i]), "edge_energy": float(case["edge_energy"][i])})
    return summaries, series, comparison_rows(cases)


def comparison_rows(cases):
    """Compare each moving configuration with its fixed-grid reference once."""
    from .peak_observations import case_terminal_peaks, peak_comparison

    groups: dict[tuple, dict[tuple, Any]] = defaultdict(dict)
    for case in cases:
        identity = (*tuple(case[k] for k in PHYSICAL), case.get("initial_specification", "default"),
                    case.get("request_specification", "default"))
        method = method_identity(case)
        if method in groups[identity]:
            raise ValueError("duplicate scientific method at the same physical/numerical coordinates")
        groups[identity][method] = case
    comparisons = []
    for members in groups.values():
        baseline = members.get(method_identity({"opinion_method": "measure"}))
        if baseline is None:
            continue
        for method, comparison in members.items():
            if method[0] != "measure_moving":
                continue
            a, b = baseline, comparison
            if not np.isclose(a["tau"][-1], b["tau"][-1], atol=1e-9, rtol=0):
                continue
            row = {**{k: a[k] for k in PHYSICAL}, **method_metadata(b),
                                "initial_specification": b.get("initial_specification", "default"),
                                "request_specification": b.get("request_specification", "default"),
                                "id": b["source"].removesuffix(".npz"),
                                "reference_id": a["source"].removesuffix(".npz"),
                                "reference_opinion_method": "measure", "observed_horizon_tau": float(a["tau"][-1]),
                                "node_energy_gap": float(b["node_energy"][-1] - a["node_energy"][-1]),
                                "edge_energy_gap": float(b["edge_energy"][-1] - a["edge_energy"][-1]),
                                "final_state_status": "recorded" if has_final(a) and has_final(b) else "not_recorded",
                                **peak_comparison(case_terminal_peaks(b), case_terminal_peaks(a)),
                                "initial_law_scope": "native representations at the same declared initial specification; "
                                "equality of the atomic state is not assumed"}
            if has_final(a) and has_final(b):
                x, m, _ = actual_final(a)
                y, n, _ = actual_final(b)
                row.update(final_actual_w1=w1(x, m, y, n), mean_gap=float(n @ y - m @ x))
            comparisons.append(row)
    return comparisons
