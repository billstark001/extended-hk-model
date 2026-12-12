"""Request adapter for the public mesoscopic runtime."""

import math
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from typing_extensions import Unpack

from common.types import PathInput
from theory.parameters import Parameters
from theory.types import FloatVector, MeasureOptions, MeasureResult, StoppingOptions


def measure_request(
    identifier: str,
    parameters: Parameters,
    *,
    initial_mass: FloatVector | None = None,
    initial_positions: FloatVector | None = None,
    initial_masses: FloatVector | None = None,
    initial_edge: Any | None = None,
    final_state: bool = True,
    snapshot_taus: Sequence[float] = (),
    stopping: StoppingOptions | None = None,
    endpoint_complement: bool = True,
    max_request_working_set_bytes: int | None = None,
) -> dict[str, Any]:
    """Translate Parameters into a public kinetic request with cell masses on [-1,1].

    Optional initial_mass is a cell law, not an empirical atomic projection.
    Moving requests may instead provide actual positions/masses and their
    joint edge law. Convert
    scaled horizon/record_tau to physical steps, retaining initial/first-step
    energy snapshots; final_state controls final rho/edge fields. Pathway
    requests include the terminal complement unless explicitly disabled.
    An explicit working-set budget is a positive integer byte limit forwarded
    to the solver; omission retains the solver's resource-policy default.
    """
    p = parameters
    p.validate()
    if not identifier:
        raise ValueError("a request identifier is required")
    if max_request_working_set_bytes is not None and (
        type(max_request_working_set_bytes) is not int or max_request_working_set_bytes <= 0
    ):
        raise ValueError("max_request_working_set_bytes must be a positive integer byte count")
    atomic = initial_positions is not None or initial_masses is not None or initial_edge is not None
    if atomic and (p.opinion_method != "measure_moving" or initial_mass is not None):
        raise ValueError("atomic initial state requires measure_moving and excludes initial_mass")
    if atomic and (initial_positions is None or initial_masses is None):
        raise ValueError("atomic initial state requires both positions and masses")
    mass = np.full(p.bins, 1 / p.bins) if initial_mass is None else np.asarray(initial_mass, dtype=float)
    if (
        mass.shape != (p.bins,)
        or not np.isfinite(mass).all()
        or np.any(mass < 0)
        or not np.isclose(mass.sum(), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("initial mass must be a normalized nonnegative bins-vector")
    steps = math.ceil(p.horizon / (p.alpha * p.dt) - 1e-12)
    interval = max(1, round(p.record_tau / (p.alpha * p.dt)))
    request: dict[str, Any] = {
        "request_id": identifier,
        "population": p.population,
        "opinion_bins": p.bins,
        "out_degree": p.degree,
        "recommendation_count": p.recommendations,
        "steps": steps,
        "record_every": interval,
        "dt": p.dt,
        "noise_diffusion": 0.0,
        "confidence_mode": "actual_support" if p.opinion_method == "measure_moving" else "cell_average",
        "dynamics": {
            "type": p.dynamics,
            "opinion_method": p.opinion_method,
            "tolerance": p.epsilon,
            "influence": p.alpha,
            "rewiring_rate": p.q,
        },
        "recommender": {
            "type": p.recommender,
            "steepness": p.steepness,
            "random_ratio": 0.0,
            "opinion_tolerance": p.opinion_tolerance,
        },
        "initial": {"type": "categorical", "opinion_min": -1.0, "opinion_max": 1.0, "probabilities": mass.tolist()},
        "resolution": {
            "opinion_quadrature_points": p.quadrature,
            "opinion_quadrature_rule": "gauss_hermite",
            "confidence_quadrature_points": 8,
            "score_max": 64,
            "distance_grid_size": 512,
        },
        "observables": {
            "polarization": True,
            "subjective": False,
            "homophily": True,
            "homophily_raw": False,
            "node_energy": True,
            "edge_energy": True,
            "pathway": False,
            "endpoint_complement": endpoint_complement,
            "polarization_first_passage": False,
            "homophily_first_passage": False,
            "polarization_threshold": 0.8,
            "homophily_threshold": 0.8,
            "minimum_bandwidth": 0.02,
            "objective_effective_samples": 500,
        },
        "snapshots": {
            "record_steps": sorted({0, 1, *(min(steps, round(t / (p.alpha * p.dt))) for t in snapshot_taus)}),
            "rho": True,
            "edge": bool(snapshot_taus),
            "velocity": False,
            "rewiring_flux": False,
            "node_potential": True,
            "edge_potential": True,
            "final_rho": final_state,
            "final_edge": final_state,
            "final_node_potential": False,
            "final_edge_potential": False,
        },
        "stopping": {
            "mode": "fixed_steps",
            "minimum_steps": 0,
            "check_every": 1,
            "patience_steps": 1,
            "state_l1_tolerance": 0.0,
            "energy_absolute_tolerance": 0.0,
            "energy_relative_tolerance": 0.0,
        },
    }

    if p.opinion_method == "measure_moving":
        request["moving"] = {
            "representation_version": p.moving_representation_version,
            "supports_per_bin": p.moving_supports_per_bin,
            "hk_closure": p.moving_hk_closure,
            "structure_mode": p.moving_structure_mode,
        }
        if initial_mass is None:
            request["initial"].update(type="uniform", probabilities=[])
        if atomic:
            positions = np.asarray(initial_positions, dtype=float)
            masses = np.asarray(initial_masses, dtype=float)
            if (
                positions.ndim != 1
                or positions.size == 0
                or masses.shape != positions.shape
                or not np.isfinite(positions).all()
                or not np.isfinite(masses).all()
                or np.any(np.abs(positions) > 1)
                or np.any(masses < 0)
                or not np.isclose(masses.sum(), 1, rtol=0, atol=1e-10)
            ):
                raise ValueError("atomic initial state requires finite positions in [-1,1] and normalized masses")
            request["initial"].update(type="atoms", positions=positions.tolist(), masses=masses.tolist())
            if initial_edge is not None:
                edge = np.asarray(initial_edge, dtype=float)
                if edge.size == positions.size**2:
                    edge = edge.reshape(positions.size, positions.size)
                if (
                    edge.shape != (positions.size, positions.size)
                    or not np.isfinite(edge).all()
                    or np.any(edge < 0)
                    or not np.allclose(edge.sum(axis=1), p.degree * masses, rtol=0, atol=1e-10)
                ):
                    raise ValueError("atomic edge law must be nonnegative with row sums degree*masses")
                request["initial"]["edge"] = edge.tolist()

    if stopping is not None:
        request["stopping"].update(stopping)
    if max_request_working_set_bytes is not None:
        request["max_request_working_set_bytes"] = max_request_working_set_bytes
    return request


def run_measure(
    binary: PathInput, identifier: str, parameters: Parameters, **options: Unpack[MeasureOptions]
) -> MeasureResult:
    """Use the binding's exact codec with cancellable subprocess transport."""
    import json

    from smp_meso_bindings.kinetic_runner import decode_kinetic_response, prepare_kinetic_request

    from common.runtime.process import run_jsonl

    request = prepare_kinetic_request(measure_request(identifier, parameters, **options))
    response = decode_kinetic_response(json.loads(run_jsonl(binary, json.dumps(request) + "\n", arguments=("batch",))))
    if (
        response.get("request_id") != identifier
        or response.get("error")
        or not isinstance(response.get("result"), dict)
    ):
        raise RuntimeError(f"{identifier}: invalid kinetic response: {response.get('error')}")
    return cast(MeasureResult, response["result"])
