"""Publication layouts selected from scientific tables, independently of batches."""

from math import isfinite
from pathlib import Path

import matplotlib.pyplot as plt

from common.io.json import atomic_json, sha

from .figure_style import publication_style
from .figures import Analysis

LAYOUTS = ("scaling", "recommendation", "matched", "numerical_controls")
IDENTITY_SELECTORS = {"initial_specification", "request_specification", "producer_cohort",
                      "micro_producer", "pair_producer", "initial_hash", "initial"}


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


def plot(directory, output=None, *, figures=None, parameters=None):
    """Render supported layouts and authenticate their selected observations."""
    from .exploration import plot as energy_plot
    from .figures import numerical_controls, scaling
    from .matched_figures import render as matched
    from .selected_figures import recommendation

    data = Analysis(directory)
    output = Path(output).resolve() if output else data.root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    parameters = dict(parameters or {})
    roles = {role for task in data.plan["tasks"] for role in task.get("roles", [])}
    available = {
        "scaling": "scaling" in roles and data.has("scaling.csv"),
        "recommendation": "effects" in roles and data.has("mean_release.csv") and data.has("recommendation.csv"),
        "matched": "matched" in roles and data.has("matched_curves_by_peaks.csv") and data.has("conditional_means_by_peaks.csv"),
        "numerical_controls": "numerics" in roles and data.has("numerics.csv"),
    }
    requested = list(dict.fromkeys(figures)) if figures is not None else [name for name in LAYOUTS if available[name]]
    for name in requested:
        if name not in LAYOUTS:
            raise ValueError(f"unknown publication layout: {name}")
        if not available[name]:
            raise ValueError(f"{name} requires its selected scientific analysis tables; run analyze first")
    files: set[str] = set()
    energy_inputs: dict[str, str] = {}
    if figures is None:
        energy_plot(directory, output)
        from common.io.json import read_json

        energy_manifest = read_json(output / "manifest.json")
        files.update(energy_manifest["output_sha256"])
        energy_inputs.update(energy_manifest["inputs"])
    captions: dict[str, str] = {}
    rendered = {}
    with plt.rc_context(publication_style()):
        if "scaling" in requested:
            rendered["scaling"] = scaling(data, output, captions, parameters=parameters)
        if "recommendation" in requested:
            tables = {name: data.rows(name, None) for name in ("mean_release.csv", "recommendation.csv")}
            rendered["recommendation"] = recommendation(tables, output, parameters=parameters)
            files.update(("recommendation.pdf", "recommendation.png"))
        if "matched" in requested:
            tables = {name: data.rows(name, None) for name in ("matched_curves_by_peaks.csv", "conditional_means_by_peaks.csv")}
            rendered["matched"] = matched(tables, output, parameters=parameters)
            files.update(rendered["matched"]["files"])
        if "numerical_controls" in requested:
            epsilon = parameters.get("epsilon", data.plan["analysis_protocol"]["baseline_epsilon"])
            rendered["numerical_controls"] = numerical_controls(data, epsilon, output, captions, parameters=parameters)
    for stem in captions:
        relative = Path(stem).relative_to(output).as_posix()
        files.update(relative + suffix for suffix in (".pdf", ".png", ".txt"))
    sources = (Path(__file__), Path(__file__).with_name("figures.py"), Path(__file__).with_name("figure_style.py"),
               Path(__file__).with_name("rate_grid_plots.py"), Path(__file__).with_name("matched_figures.py"),
               Path(__file__).with_name("selected_figures.py"), Path(__file__).with_name("exploration.py"))
    manifest = {
        "schema": 1, "plan_fingerprint": data.plan["plan_fingerprint"],
        "analysis_manifest_sha256": sha(data.root / "analysis_manifest.json"),
        "data_manifest_sha256": sha(data.root / "data_manifest.json"),
        "parameters": parameters, "layouts": rendered,
        "inputs": {**energy_inputs, **data.used, **data.bundle.used},
        "font": publication_style(),
        "renderer_sources": {path.name: sha(path) for path in sources},
        "figures": sorted(name for name in files if name.endswith(".pdf")),
        "output_sha256": {name: sha(output / name) for name in sorted(files)},
    }
    atomic_json(output / "manifest.json", manifest)
    atomic_json(data.root / "figure_manifest.json", manifest)
    return output
