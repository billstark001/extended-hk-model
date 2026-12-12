"""Explicit request schema for archived energy scans; contains no solver.

Historical caches retain their recorded adapter hash. Newly generated caches
record this adapter and the current Go binary; they are a separate run.
"""

from dataclasses import asdict, dataclass

from theory.parameters import Parameters
from theory.runtime.measure import measure_request


@dataclass(frozen=True)
class KineticParameters:
    """Physical update probabilities and fixed-step controls for archived scan requests; rates are not implicitly scaled by influence."""

    epsilon: float = 0.4
    influence: float = 0.01
    rewiring: float = 0.02
    dynamics: str = "hk"
    opinion_method: str = "measure"
    mean_degree: int = 15
    recsys_count: int = 10
    recsys: str = "random"
    opinion_tolerance: float = 0.4
    recommendation_steepness: float = 1.0
    recommendation_random_ratio: float = 0.0
    noise_diffusion: float = 0.0
    grid_size: int = 161
    dt: float = 1.0
    steps: int = 10000
    record_every: int = 1
    confidence_mode: str | None = None
    moving_representation_version: str = "moving_moment_v1"
    moving_supports_per_bin: int = 2
    moving_hk_closure: str = "finite_count_gaussian"
    moving_structure_mode: str = "histogram_l0"


@dataclass(frozen=True)
class KineticResolution:
    """Quadrature and numerical lookup resolutions passed directly to the public mesoscopic runtime."""

    opinion_quadrature_points: int = 9
    opinion_quadrature_rule: str = "gauss_hermite"
    confidence_quadrature_points: int = 8
    score_max: int = 64
    distance_grid_size: int = 512


@dataclass(frozen=True)
class KineticStopping:
    """Fixed-step or joint state/energy stopping thresholds and checkpoint/patience counts in runtime steps."""

    mode: str = "fixed_steps"
    minimum_steps: int = 0
    check_every: int = 1
    patience_steps: int = 1
    state_l1_tolerance: float = 0.0
    energy_absolute_tolerance: float = 0.0
    energy_relative_tolerance: float = 0.0


def kinetic_request(
    identifier,
    parameters,
    resolution,
    *,
    observable_fields=(),
    final_snapshot_fields=(),
    stopping=None,
    record_steps=(),
    snapshot_fields=(),
    endpoint_complement=True,
):
    """Build a public kinetic request for a continuous uniform initial opinion law.

    observable_fields and snapshot_fields opt into outputs; final_snapshot_fields
    contains names without the final_ prefix. Zero influence is allowed for
    rewiring-only probes. endpoint_complement includes the pathway terminal
    term by default and is independent of output selection. No solver import
    or execution occurs here.

    An unspecified confidence mode selects the method's default: cell_average
    for fixed cells and actual_support for moving atoms. Explicit incompatible
    moving confidence modes are rejected instead of changing their meaning.
    """
    p = parameters
    if p.opinion_method == "measure_moving" and p.confidence_mode not in (None, "actual_support"):
        raise ValueError("measure_moving requires actual_support confidence")
    # The first-step splitting audit permits zero influence. Build the public
    # schema using a valid placeholder, then supply the physical update rates.
    request = measure_request(
        identifier,
        Parameters(
            dynamics=p.dynamics,
            recommender=p.recsys,
            epsilon=p.epsilon,
            alpha=0.01,
            ratio=0.0,
            degree=p.mean_degree,
            recommendations=p.recsys_count,
            bins=p.grid_size,
            dt=p.dt,
            horizon=0.01 * p.dt,
            steepness=p.recommendation_steepness,
            opinion_tolerance=p.opinion_tolerance,
            opinion_method=p.opinion_method if p.opinion_method == "measure_moving" else "measure",
            moving_representation_version=p.moving_representation_version,
            moving_supports_per_bin=p.moving_supports_per_bin,
            moving_hk_closure=p.moving_hk_closure,
            moving_structure_mode=p.moving_structure_mode,
        ),
        endpoint_complement=endpoint_complement,
    )
    request.update(
        steps=p.steps, record_every=p.record_every, noise_diffusion=p.noise_diffusion
    )
    if p.confidence_mode is not None:
        request["confidence_mode"] = p.confidence_mode
    request["dynamics"].update(influence=p.influence, rewiring_rate=p.rewiring, opinion_method=p.opinion_method)
    request["recommender"]["random_ratio"] = p.recommendation_random_ratio
    request["resolution"] = asdict(resolution)
    # Preserve the original continuous uniform initial law.
    request["initial"].update(type="uniform", probabilities=[])
    for key, value in request["observables"].items():
        if isinstance(value, bool) and key != "endpoint_complement":
            request["observables"][key] = key in observable_fields
    request["snapshots"]["record_steps"] = list(record_steps)
    for key, value in request["snapshots"].items():
        if isinstance(value, bool):
            request["snapshots"][key] = (
                key[6:] in final_snapshot_fields if key.startswith("final_") else key in snapshot_fields
            )
    request["stopping"] = asdict(stopping or KineticStopping())
    return request
