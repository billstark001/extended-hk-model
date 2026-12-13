"""Compatible small-alpha and nominal-population comparisons in scaled time."""

from collections import defaultdict

from theory.scaling import curve_distance, residual_area_comparison

from ...evidence.peak_observations import case_terminal_peaks, peak_comparison


def scaling_rows(cases, *, population=False):
    """Return channel-wise curve gaps within matching physical/numerical groups; reference the smallest alpha or, for population=True, the largest N."""
    groups = defaultdict(list)
    for case in cases:
        # Compare only matching laws, kernels, confidence geometry and resolutions.
        group: tuple[object, ...] = (
            case["dynamics"],
            case.get("recommender", "random"),
            case.get("steepness", 1),
            case.get("quadrature", 9),
            case["epsilon"],
            round(case["r"], 9),
            case.get("bins", 161),
            case.get("degree", 15),
            case.get("recommendations", 10),
            case.get("opinion_tolerance", 0.4),
            case.get("record_tau"),
            case.get("horizon"),
            case.get("initial_specification", "default"),
            case.get("dt", 1),
            case.get("noise_diffusion", 0),
            case.get("confidence_mode", "cell_average"),
            case.get("initial_law", "uniform[-1,1]"),
            case.get("opinion_method", "measure"),
            case.get("moving_representation_version"),
            case.get("moving_supports_per_bin"),
            case.get("moving_hk_closure"),
            case.get("moving_structure_mode"),
        )
        if population:
            group += (case["alpha"],)
        else:
            group += (case.get("population", 500),)
        groups[group].append(case)
    rows = []
    for members in groups.values():
        if len(members) < 2:
            continue
        reference = (
            max(members, key=lambda c: c["population"]) if population else min(members, key=lambda c: c["alpha"])
        )
        for case in members:
            if case is reference:
                continue
            peaks = peak_comparison(case_terminal_peaks(case), case_terminal_peaks(reference))
            for name in ("node_energy", "edge_energy"):
                distance = curve_distance(reference["tau"], reference[name], case["tau"], case[name])
                # ``horizon`` is the requested scientific window used above to
                # define comparable groups. Early stopping changes the observed
                # endpoints and their common comparison window, not that request.
                comparison_horizon = distance.pop("horizon")
                rows.append(
                    {
                        "dynamics": case["dynamics"],
                        "recommender": case.get("recommender", "random"),
                        "steepness": case.get("steepness", 1),
                        "quadrature": case.get("quadrature", 9),
                        "epsilon": case["epsilon"],
                        "r": case["r"],
                        "alpha": case["alpha"],
                        "reference_alpha": reference["alpha"],
                        "population": case.get("population", 500),
                        "reference_population": reference.get("population", 500),
                        **{k: case[k] for k in ("degree", "recommendations", "opinion_tolerance", "bins", "dt",
                                               "horizon", "record_tau", "initial_specification") if k in case},
                        "observed_horizon_tau": float(case["tau"][-1]),
                        "reference_observed_horizon_tau": float(reference["tau"][-1]),
                        "comparison_horizon_tau": comparison_horizon,
                        "energy": name,
                        "area_reference": "own_endpoint",
                        "area_horizon_policy": "each_observed_endpoint",
                        **residual_area_comparison(reference["tau"], reference[name], case["tau"], case[name]),
                        **peaks,
                        **{k: v for k, v in case.items() if k == "opinion_method" or k.startswith("moving_")},
                        **distance,
                    }
                )
    return rows
