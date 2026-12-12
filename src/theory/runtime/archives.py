"""Parameter-bound NPZ measurement serialization with explicit timestamps."""

import json
from pathlib import Path
from typing import Any, cast

import numpy as np

from theory.types import MeasureResult, MeasureTask


def save_result(path: Path, item: MeasureTask, result: MeasureResult) -> None:
    """Persist one sweep result as NPZ, restoring first-step energies while keeping other observables on their original timestamps."""
    series = {key: np.asarray(value) for key, value in result["series"].items()}
    if not {"time", "node_energy", "edge_energy"} <= series.keys():
        raise ValueError(f"{item['id']}: missing energy time series")
    snapshots = result.get("snapshots", {})
    # Retain the first update when the ordinary recorder is coarser. This is
    # essential for large r, where much edge release happens in the first step.
    first = item["parameters"]["dt"]
    if len(series["time"]) > 1 and series["time"][1] > first + 1e-12:
        if "node_energy" in snapshots and "edge_energy" in snapshots:
            node = np.asarray(snapshots["node_energy"])[1]
            edge = np.asarray(snapshots["edge_energy"])[1]
        elif item["parameters"].get("opinion_method", "measure") == "measure_moving":
            raise ValueError("moving snapshots must retain actual-support energies at the first update")
        else:
            rho = np.asarray(snapshots["rho"])[1]
            node = 0.5 * np.sum(rho * np.asarray(snapshots["node_potential"])[1])
            edge = np.nansum(rho * np.asarray(snapshots["edge_potential"])[1])
        for key in series:
            if key in ("time", "node_energy", "edge_energy"):
                value = {"time": first, "node_energy": node, "edge_energy": edge}[key]
                series[key] = np.insert(series[key], 1, value)
        # Other observables keep their own regular timestamps; never invent a
        # polarization/homophily value at the inserted energy timestamp.
        series["observable_time"] = np.asarray(result["series"]["time"])
    else:
        series["observable_time"] = series["time"].copy()
    series["tau"] = series["time"] * item["parameters"]["alpha"]
    for key, value in snapshots.items():
        if value is not None:
            name = key if key.startswith("final_") else "snapshot_" + key
            if key == "moving_ledgers":
                # A Unicode vector remains readable with allow_pickle=False.
                # Each entry describes one opportunity step, never an interval sum.
                series[name + "_json"] = np.asarray([json.dumps(ledger, sort_keys=True, allow_nan=False) for ledger in value], dtype=str)
            else:
                series[name] = np.asarray(value, dtype=float)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            metadata=json.dumps(item, sort_keys=True),
            diagnostics=json.dumps(result["diagnostics"], sort_keys=True),
            **cast(dict[str, Any], series),
        )
    temporary.replace(path)
