"""Portable energy panels for arbitrary selected parts and composed datasets."""

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist

from common.io.json import atomic_json, fingerprint, sha
from common.plotting.figures import save

from .figures import Analysis

PHYSICAL = (
    "dynamics", "recommender", "steepness", "epsilon", "ratio", "alpha",
    "degree", "recommendations", "population", "dt", "horizon",
)
def method_label(parameters):
    method = parameters.get("opinion_method", "measure")
    detail = [f"B{parameters['bins']}", f"Q{parameters['quadrature']}"]
    if method == "measure_moving":
        method = parameters["moving_representation_version"]
        detail.append(f"supports={parameters['moving_supports_per_bin']}")
        detail.append(parameters["moving_hk_closure"] + "/" + parameters["moving_structure_mode"])
    return method + " / " + ", ".join(detail)


def plot(directory, output=None):
    """Render available scientific coordinates without requiring a paper grid."""
    analysis = Analysis(directory)
    bundle = analysis.bundle
    output = Path(output).resolve() if output else bundle.root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple, dict[str, tuple]] = defaultdict(dict)

    def add(task, frames, *, initial_hash="continuum", micro=False):
        if not frames:
            return
        p = task["parameters"]
        time = np.asarray([frame["time"] for frame in frames]) * p["alpha"]
        prefix = "exact_" if micro else ""
        values = {
            channel: np.asarray([frame[prefix + channel + "_energy"] for frame in frames])
            for channel in ("node", "edge")
        }
        coordinate = tuple(p[name] for name in PHYSICAL) + (initial_hash,)
        label = f"micro / process {task['process_seed']}" if micro else method_label(p)
        # Identical plotted traces may share pixels; they never become extra
        # process repetitions in the statistical analysis.
        identity = fingerprint({"label": label, "time": time.tolist(),
                                **{name: value.tolist() for name, value in values.items()}})
        groups[coordinate][identity] = (label, time, values, micro)

    for task in bundle.tasks.values():
        if "relaxation" in task or task["id"] not in bundle.manifest["records"]:
            continue
        if task["kind"] == "measure":
            case = bundle.case(task, fields=False)
            frames = [{"time": tau / task["parameters"]["alpha"],
                       "node_energy": node, "edge_energy": edge}
                      for tau, node, edge in zip(case["tau"], case["node_energy"], case["edge_energy"])]
            add(task, frames)
        elif task["kind"] == "pair":
            result = bundle.prediction(task, fields=False)["result"]
            add(task, result["pair"]["frames"], initial_hash=result["initial_hash"])
    tasks = bundle.analysis_tasks()
    for task in tasks.values():
        if task["kind"] != "micro":
            continue
        result = bundle.record(task, fields=False)["result"]
        add(task, result["frames"], initial_hash=result["initial_hash"], micro=True)
        if "pair" in result:
            add(task, result["pair"]["frames"], initial_hash=result["initial_hash"])
    pages = []
    items = sorted(groups.items(), key=lambda item: repr(item[0]))
    labels = sorted({trace[0] for group in groups.values() for trace in group.values() if not trace[3]})
    colors = {label: f"C{index % 10}" for index, label in enumerate(labels)}
    for start in range(0, len(items), 4):
        selected = items[start:start + 4]
        fig, axes = plt.subplots(len(selected), 2, figsize=(12, 3 * len(selected) + 1.4), squeeze=False)
        for row, (coordinate, traces) in enumerate(selected):
            p = dict(zip(PHYSICAL, coordinate[:-1]))
            initial = coordinate[-1]
            title = f"{p['dynamics']} / {p['recommender']}({p['steepness']:g})"
            detail = f"epsilon={p['epsilon']:g}, r={p['ratio']:g}, alpha={p['alpha']:g}, N={p['population']}"
            if initial != "continuum":
                detail += " / Xi0=" + initial[:8]
            for column, channel in enumerate(("node", "edge")):
                ax = axes[row, column]
                for label, time, values, micro in sorted(traces.values(), key=lambda trace: trace[0]):
                    ax.plot(time, values[channel], label="microscopic processes" if micro else label,
                            lw=0.8 if micro else 1.25, alpha=0.45 if micro else 1,
                            color="0.4" if micro else colors[label])
                ax.set(xlabel="Scaled time tau", ylabel="Energy")
                ax.set_title(title + " / " + channel + "\n" + detail, fontsize=9)
                ax.grid(alpha=.2)
        legend: dict[str, Artist] = {}
        for ax in axes.ravel():
            handles, legend_labels = ax.get_legend_handles_labels()
            legend.update(zip(legend_labels, handles))
        from textwrap import fill

        fig.legend(list(legend.values()), [fill(label, 65) for label in legend],
                   loc="lower center", fontsize=7, ncol=2)
        fig.tight_layout(rect=(0, 1.35 / fig.get_figheight(), 1, 1))
        name = f"energy_{start // 4 + 1:03d}"
        save(fig, output / name)
        plt.close(fig)
        pages.append(name)
    manifest = {
        "schema": 1, "plan_fingerprint": bundle.plan["plan_fingerprint"],
        "analysis_manifest_sha256": sha(bundle.root / "analysis_manifest.json"),
        "data_manifest_sha256": sha(bundle.root / "data_manifest.json"),
        "renderer_sha256": sha(Path(__file__)), "inputs": bundle.used,
        "figures": [name + ".pdf" for name in pages],
        "scope": "selected experiment parts; continuum and full-Xi0 predictions have separate panels",
        "output_sha256": {name + suffix: sha(output / (name + suffix))
                          for name in pages for suffix in (".pdf", ".png")},
    }
    if (bundle.root / "composition.json").exists():
        manifest["composition_sha256"] = sha(bundle.root / "composition.json")
    atomic_json(output / "manifest.json", manifest)
    atomic_json(bundle.root / "figure_manifest.json", manifest)
    analysis.close()
    return output
