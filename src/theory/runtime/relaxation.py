"""Validation of the split-budget adapter contract at execution and portable export."""

import math

import numpy as np


def micro_limits(task):
    """Only the observed-list experiment opts into the longer common window."""
    stop = task["micro_stopping"]
    if task.get("execution") != "micro_only" or stop.get("mode") != "ehk_natural":
        raise ValueError("EHK natural stopping requires an explicit micro_only task")
    if "relaxation" not in task:
        if stop != {"mode": "ehk_natural"}:
            raise ValueError("invalid microscopic stopping contract")
        return 1, 20_000
    minimum = stop.get("minimum_steps")
    options = task["relaxation"]
    if (
        type(minimum) is not int
        or not 1 <= minimum <= 24_000
        or options != {"eligibility": "observed", "detail_steps": minimum}
    ):
        raise ValueError("invalid list observation or minimum stopping window")
    return minimum, 24_000


def _validate_micro_history(task, result, executed):
    from ..parameters import Parameters
    from ..relaxation.eligibility import validated_observations

    obs = result["relaxation"]
    detail = task["relaxation"]["detail_steps"]
    p = Parameters(**task["parameters"])
    validated_observations(p, obs, executed=executed, detail_steps=detail)
    rewires = np.asarray([frame.get("rewires") for frame in result["frames"]])
    if (
        rewires.shape != (executed + 1,)
        or rewires.dtype.kind not in "iu"
        or rewires[0] != 0
        or np.any(rewires[1:] < rewires[:-1])
        or np.any(np.diff(rewires) > obs["eligible"])
    ):
        raise ValueError("invalid cumulative microscopic rewires")
    displacement = np.asarray(obs["max_displacement"])
    if displacement.shape != (executed,) or not np.isfinite(displacement).all() or (displacement < 0).any():
        raise ValueError("invalid microscopic max_displacement")

    # Use SMP's recorded counter. It increments by one or resets to zero.
    stable = np.asarray(obs["stable_steps"])
    if (
        stable.shape != (executed,)
        or stable.dtype.kind not in "iu"
        or np.any((stable != 0) & (np.diff(stable, prepend=0) != 1))
        or stable[-1] != result["stopping"]["stable_steps"]
    ):
        raise ValueError("invalid native stability counter")
    minimum = task["micro_stopping"]["minimum_steps"]
    if (stable[minimum - 1 : -1] > 60).any():
        raise ValueError("microscopic history continued past the first natural stop")


def _validate_pair_stop(diag, stop, maximum):
    executed, stable, converged = diag["executed_steps"], diag["stable_steps"], diag["converged"]
    if type(executed) is not int or not 1 <= executed <= maximum:
        raise ValueError("invalid pair execution length")
    if type(converged) is not bool or type(stable) is not int or not 0 <= stable <= executed:
        raise ValueError("invalid pair stopping evidence")
    if not converged and (executed != maximum or diag.get("stop_reason") != "max_steps"):
        raise ValueError("incomplete pair trajectory")
    if not stop:
        if converged or stable:
            raise ValueError("fixed-horizon pair claims convergence")
        return

    # Both solvers use stopcontrol. Each check credits one full interval,
    # starting with the first check at or after the configured minimum.
    every, patience = stop["check_every"], stop["patience_steps"]
    last_check = executed - executed % every
    if (
        stop.get("mode") != "state_and_energy"
        or stable % every
        or (stable and last_check - stable + every < stop["minimum_steps"])
        or converged != (stable >= patience)
        or (
            converged
            and (
                executed != last_check
                or stable - every >= patience
                or diag.get("stop_reason") != "converged_state_and_energy"
            )
        )
    ):
        raise ValueError("unauthenticated pair stop")


def validate_relaxation(task, result):
    """Require every actual step, including an independently verified terminal frame."""
    p = task["parameters"]
    maximum = math.ceil(p["horizon"] / (p["alpha"] * p["dt"]) - 1e-12)
    micro = task["kind"] == "micro"
    if micro:
        from .completed import micro_endpoint

        executed = int(micro_endpoint(task, result))
        frames = result["frames"]
    else:
        from .completed import conservation

        pair = result["pair"]
        diag, frames = pair["diagnostics"], pair["frames"]
        conservation(diag)
        _validate_pair_stop(diag, task["request_options"].get("stopping"), maximum)
        executed = diag["executed_steps"]
    if len(frames) != executed + 1 or any(f["step"] != i or f["time"] != i for i, f in enumerate(frames)):
        raise ValueError("relaxation requires consecutive opportunities from zero to the actual stop")
    if micro:
        _validate_micro_history(task, result, executed)
    else:
        eligible = np.array([f["eligible_fraction"] for f in frames])
        if eligible[0] != 0 or not np.isfinite(eligible).all() or np.any((eligible < -1e-10) | (eligible > 1 + 1e-10)):
            raise ValueError("invalid forward eligibility")
    moving = p.get("opinion_method") == "measure_moving"
    size = 2 * p["bins"] if moving else p["bins"]
    wanted = {round(t / p["alpha"]) for t in task["request_options"]["snapshot_taus"]}
    for i in {0, 1, executed, *(k for k in wanted if k <= executed)}:
        frame = frames[i]
        fields = {"rho": size, "edge": size**2}
        if micro:
            fields.update(microscopic_opinions=p["population"], microscopic_targets=p["population"] * p["degree"])
        if moving:
            fields.update(positions=size, projected_rho=p["bins"], projected_edge=p["bins"] ** 2)
            if i and not frame.get("moving_ledger"):
                raise ValueError("missing native compression ledger")
        if any(
            np.asarray(frame.get(k, [])).size != length or not np.isfinite(frame[k]).all()
            for k, length in fields.items()
        ):
            raise ValueError(f"missing relaxation state at step {i}")
        if micro:
            targets = np.asarray(frame["microscopic_targets"]).reshape(p["population"], -1)
            if (
                targets.dtype.kind not in "iu"
                or np.any((targets < 0) | (targets >= p["population"]))
                or np.any(targets == np.arange(len(targets))[:, None])
                or np.any(np.diff(np.sort(targets, axis=1), axis=1) == 0)
            ):
                raise ValueError("invalid fixed-degree microscopic graph")
    prefix = "exact_" if micro else ""
    node, edge, rw, motion = (
        np.array([f[k] for f in frames])
        for k in (prefix + "node_energy", prefix + "edge_energy", "budget_rewire", "budget_motion")
    )
    if (
        not np.isfinite([node, edge, rw, motion]).all()
        or rw[0] != 0
        or motion[0] != 0
        or not np.allclose(edge - edge[0], rw + motion, atol=1e-10, rtol=0)
        # Fixed grids use cell-averaged confidence but centre-to-centre
        # energies. Their boundary cells can give positive signed increments.
        or ((micro or moving) and np.any(np.diff(rw) > 1e-10))
    ):
        raise ValueError("invalid signed rewiring/motion energy budget")
    return executed
