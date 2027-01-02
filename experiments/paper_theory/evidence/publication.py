"""Publication layouts selected from scientific tables, independently of batches."""

import inspect
from contextlib import closing
from math import isfinite
from pathlib import Path

import matplotlib.pyplot as plt

from common.io.json import atomic_json, sha
from theory.energy_statistics import conditional_energy_gap_statistics
from theory.scaling import energy_curve_comparison

from .figure_style import LAYOUTS, publication_style
from .figures import Analysis

IDENTITY_SELECTORS = {"initial_specification", "request_specification", "producer_cohort",
                      "micro_producer", "pair_producer", "initial_hash", "initial", "observation", "tau"}


def parse_parameters(values):
    """Share JSON decoding while allowing explicit observation-source selection."""
    from .selection import PARAMETERS, ExperimentSelection, parse_assignments

    selected = parse_assignments(values)
    unknown = selected.keys() - PARAMETERS - IDENTITY_SELECTORS
    if unknown:
        raise ValueError("unknown plot parameters: " + ", ".join(sorted(unknown)))
    ExperimentSelection(parameters={key: value for key, value in selected.items() if key in PARAMETERS})
    for key in selected.keys() & IDENTITY_SELECTORS:
        value = selected[key]
        if not isinstance(value, (str, int, float, bool)) or isinstance(value, float) and not isfinite(value):
            raise ValueError(f"plot selector {key} must be a finite JSON scalar")
    return selected


def plot(directory, output=None, *, figures=None, parameters=None, benchmark_dir=None,
         comparison_metric="relative_mean_absolute_gap", comparison_horizon=None, window_policy="pair_max_last_value"):
    """Render supported layouts and authenticate their selected observations."""
    if (benchmark_dir is not None) != ("prediction_errors" in (figures or ())):
        raise ValueError("prediction_errors and benchmark_dir must be specified together")
    with closing(Analysis(directory)) as data:
        return _plot(data, output, figures, parameters, benchmark_dir, comparison_metric, comparison_horizon, window_policy)


def _plot(data, output, figures, parameters, benchmark_dir, comparison_metric, comparison_horizon, window_policy):
    from .exploration import plot as energy_plot
    from .figures import numerical_controls, scaling
    from .matched_figures import AREAS, CURVES
    from .matched_figures import render as matched
    from .micro_population_figures import STRUCTURE, VARIATION
    from .micro_population_figures import render as micro_population
    from .microscopic_relaxation_figures import render as microscopic_relaxation
    from .population_release import GROUP_TABLE, PROCESS_TABLE, SUMMARY_TABLE
    from .population_release_figures import render_tables as population_release
    from .prediction_error_figures import render as prediction_errors
    from .relaxation_figures import render as relaxation
    from .relaxation_figures import select_comparison
    from .selected_figures import recommendation, response_factors

    output = Path(output).resolve() if output else data.root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    parameters = dict(parameters or {})
    roles = {role for task in data.plan["tasks"] for role in task.get("roles", [])}
    available = {
        "scaling": "scaling" in roles and data.has("scaling"),
        "recommendation": "effects" in roles and data.has("mean_release") and data.has("recommendation"),
        "matched": "matched" in roles and data.has(CURVES) and data.has(AREAS),
        "numerical_controls": "numerics" in roles and data.has("numerics"),
        "response_factors": "matched" in roles and data.has("conditional_means") and data.has("conditional_energy_gaps"),
        "population_micro": "population" in roles and data.has(STRUCTURE) and data.has(VARIATION),
        "population_release": "population" in roles and all(data.has(name) for name in (PROCESS_TABLE, GROUP_TABLE, SUMMARY_TABLE)),
    }
    selection, methods = select_comparison(data, parameters)
    available["matched_relaxation"] = "micro" in methods and bool({"fixed", "moving"} & methods)
    available["microscopic_relaxation"] = "micro" in methods and all(
        data.has("relaxation_full_" + name) for name in ("clocks", "contrasts", "means")
    )
    available["prediction_errors"] = {"micro", "fixed", "moving"} <= methods and all(
        data.has(name) for name in ("relaxation_runs", "relaxation_area_errors", "relaxation_full_contrasts")
    )
    available["rewiring_eligibility"] = {"micro", "moving", "edge_stock", "receiver"} <= methods
    explicit = {"response_factors", "microscopic_relaxation", "prediction_errors"}
    requested = list(dict.fromkeys(figures)) if figures is not None else [
        name for name in LAYOUTS if name not in explicit and available[name]
    ]
    if figures is None and "population_release" in requested:
        summary = data.rows(SUMMARY_TABLE, None)
        epsilon = parameters.get("epsilon", .4 if any(row["epsilon"] == .4 for row in summary) else summary[0]["epsilon"])
        from .population_release_figures import METRICS, POPULATIONS, RECOMMENDERS, RULES

        expected = {(metric, rule, rec, n) for metric in METRICS for rule in RULES
                    for rec in RECOMMENDERS for n in POPULATIONS}
        observed = {(row["metric"], row["rule"], row["recommender"], row["population"])
                    for row in summary if row["epsilon"] == epsilon}
        if not expected <= observed:
            requested.remove("population_release")
    for name in requested:
        if name not in LAYOUTS:
            raise ValueError(f"unknown publication layout: {name}")
        if not available[name]:
            raise ValueError(f"{name} requires its selected scientific analysis tables; run analyze first")
    files: set[str] = set()
    energy_inputs: dict[str, str] = {}
    standalone = {"population_micro", "population_release", "matched_relaxation", "rewiring_eligibility"}
    if figures is None and ((not requested and roles != {"matched_relaxation"}) or set(requested) - standalone):
        energy_plot(data.root, output)
        from common.io.json import read_json

        energy_manifest = read_json(output / "manifest.json")
        files.update(energy_manifest["output_sha256"])
        energy_inputs.update(energy_manifest["inputs"])
    captions: dict[str, str] = {}
    rendered = {}
    with plt.rc_context(publication_style()):
        if "scaling" in requested:
            rendered["scaling"] = scaling(data, output, captions, parameters=parameters,
                                          comparison_metric=comparison_metric, comparison_horizon=comparison_horizon,
                                          window_policy=window_policy)
        if "recommendation" in requested:
            tables = {name: data.rows(name, None) for name in ("mean_release", "recommendation")}
            rendered["recommendation"] = recommendation(tables, output, parameters=parameters)
            files.update(("recommendation.pdf", "recommendation.png"))
        for layout in ("matched_relaxation", "rewiring_eligibility"):
            if layout in requested:
                rendered[layout] = relaxation(data, output, layout, selection, methods)
                files.update(rendered[layout]["files"])
        if "microscopic_relaxation" in requested:
            rendered["microscopic_relaxation"] = microscopic_relaxation(data, output, selection)
            files.update(rendered["microscopic_relaxation"]["files"])
        if "prediction_errors" in requested:
            with closing(Analysis(benchmark_dir)) as benchmark:
                if not all(benchmark.has(name) for name in ("conditional_means", "conditional_energy_gaps")):
                    raise ValueError("benchmark_dir requires analyzed matched response factors and energy gaps")
                supplement = prediction_errors(data, benchmark, output, selection)
                supplement["benchmark"].update({
                    "plan_fingerprint": benchmark.plan["plan_fingerprint"],
                    "analysis_manifest_sha256": sha(benchmark.root / "analysis_manifest.json"),
                    "data_manifest_sha256": sha(benchmark.root / "data_manifest.json"),
                    "inputs": {**benchmark.used, **benchmark.bundle.used},
                })
                rendered["prediction_errors"] = supplement
                files.update(supplement["files"])
        if "matched" in requested:
            tables = {name: data.rows(name, None) for name in (CURVES, AREAS)}
            rendered["matched"] = matched(tables, output, parameters=parameters)
            files.update(rendered["matched"]["files"])
        if "response_factors" in requested:
            tables = {name: data.rows(name, None) for name in ("conditional_means", "conditional_energy_gaps")}
            rendered["response_factors"] = response_factors(tables, output, parameters=parameters)
            caption = rendered["response_factors"]["caption"]
            (output / "response_factors.txt").write_text(caption + "\n", encoding="utf-8")
            files.update(("response_factors.pdf", "response_factors.png", "response_factors.txt",
                          "response_factors.csv", "energy_prediction_errors.csv"))
        if "numerical_controls" in requested:
            epsilon = parameters.get("epsilon")
            rendered["numerical_controls"] = numerical_controls(
                data, epsilon, output, captions, parameters=parameters,
                comparison_metric=comparison_metric, comparison_horizon=comparison_horizon, window_policy=window_policy)
        if "population_micro" in requested:
            tables = {name: data.rows(name, None) for name in (STRUCTURE, VARIATION)}
            rendered["population_micro"] = micro_population(tables, output, parameters=parameters)
            files.update(rendered["population_micro"]["files"])
        if "population_release" in requested:
            tables = {name: data.rows(name, None) for name in (PROCESS_TABLE, GROUP_TABLE, SUMMARY_TABLE)}
            rendered["population_release"] = population_release(tables, output, parameters=parameters)
            files.update((*rendered["population_release"]["files"], "plot_manifest.json"))
    for stem in captions:
        relative = Path(stem).relative_to(output).as_posix()
        files.update(relative + suffix for suffix in (".pdf", ".png", ".txt"))
    sources: tuple[Path, ...] = (Path(__file__), Path(__file__).with_name("figures.py"), Path(__file__).with_name("figure_style.py"),
               Path(__file__).with_name("rate_grid_plots.py"), Path(__file__).with_name("matched_figures.py"),
               Path(__file__).with_name("selected_figures.py"), Path(__file__).with_name("exploration.py"),
               Path(__file__).with_name("micro_population_figures.py"), Path(__file__).with_name("population_release_figures.py"))
    if set(rendered) & {"matched_relaxation", "rewiring_eligibility", "microscopic_relaxation", "prediction_errors"}:
        sources += (Path(__file__).with_name("relaxation_figures.py"),)
    for layout, renderer in (("microscopic_relaxation", microscopic_relaxation), ("prediction_errors", prediction_errors)):
        if layout in rendered:
            sources += (Path(inspect.getfile(renderer)),)
    manifest = {
        "schema": 1, "plan_fingerprint": data.plan["plan_fingerprint"],
        "analysis_manifest_sha256": sha(data.root / "analysis_manifest.json"),
        "data_manifest_sha256": sha(data.root / "data_manifest.json"),
        "parameters": parameters, "layouts": rendered,
        "inputs": {**energy_inputs, **data.used, **data.bundle.used},
        "font": publication_style(),
        "renderer_sources": {path.name: sha(path) for path in sources},
        "calculation_sources": {function.__module__: sha(Path(inspect.getfile(function)))
                                for function in (energy_curve_comparison, conditional_energy_gap_statistics)},
        "figures": sorted(name for name in files if name.endswith(".pdf")),
        "output_sha256": {name: sha(output / name) for name in sorted(files)},
    }
    atomic_json(output / "manifest.json", manifest)
    atomic_json(data.root / "figure_manifest.json", manifest)
    return output
