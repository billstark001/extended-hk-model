"""Shared empirical initial states for loss decomposition and eligibility ablations."""

from dataclasses import replace
from typing import cast

from theory.parameters import Parameters
from theory.types import Task

from ..types import MainPlan, MainProfile
from .main_design import StudyDesign, StudySettings, stopping_options
from .selection import ExperimentSelection, apply_selection

PROFILE = "matched_relaxation"
SMOKE = "smoke_matched_relaxation"


def design(profile: MainProfile, horizon=None, *, selection: ExperimentSelection | None = None) -> MainPlan:
    """Use the population seed generator and the same independent micro/pair lifecycle as matched."""
    smoke = profile == SMOKE
    end, cutoff, short, late = (4.0, 2.0, 1.0, 1.0) if smoke else (480.0, 30.0, 10.0, 20.0)
    if horizon is not None and horizon != end:
        raise ValueError(f"{profile} has a fixed analysis horizon of {end}")
    selection = selection or ExperimentSelection()
    # This study has two clocks and four distinct representations/treatments.
    # A global clock/method override would silently collapse the ablation arms.
    allowed = {"epsilon", "bins", "quadrature", "population"}
    if set(selection.parameters) - allowed or set(selection.request_options) - {"max_request_working_set_bytes"}:
        raise ValueError("matched_relaxation supports epsilon, bins, quadrature, population and working-set overrides")
    n, bins, q = (60, 21, 3) if smoke else (500, 241, 33)
    settings = StudySettings(
        horizon=end,
        bins=bins,
        quadrature=q,
        epsilons=(0.4,),
        record_tau=0.02,
        populations=(n,),
        population_horizon=end,
        matched_population=n,
        population_kernel_indices=(0, 2),
        population_initials=2 if smoke else 4,
        population_branches=2 if smoke else 8,
        matched_branches=2 if smoke else 8,
        snapshot_taus=(0.0, 0.02, 1.0, 2.0, 4.0, 5.0, 10.0, 20.0, 24.0, 30.0, 120.0, 240.0, 480.0),
    )
    plan = StudyDesign(settings).freeze(profile, ("population",))
    tasks = []
    detail = round(cutoff / 0.02)
    for source in plan["tasks"]:
        task = {**source, "roles": [PROFILE]}
        tasks.append(
            {
                **task,
                "execution": "micro_only",
                "micro_stopping": {"mode": "ehk_natural", "minimum_steps": detail},
                "relaxation": {"eligibility": "observed", "detail_steps": detail},
            }
        )
        # Branch labels are canonicalized and duplicates removed by apply_selection.
        for method, mode in (
            ("measure", "finite"),
            ("measure_moving", "finite"),
            ("measure_moving", "edge_stock"),
            ("measure_moving", "receiver"),
        ):
            p = replace(
                Parameters(**source["parameters"]), opinion_method=method, horizon=end if mode == "finite" else short
            )
            options = dict(source["request_options"])
            if method == "measure_moving":
                # Per-step diagnostics and native B241 snapshots exceed the default HK admission estimate.
                options["max_request_working_set_bytes"] = 1 << 30
            if mode == "finite":
                stopping = stopping_options(p)
                if smoke:
                    stopping["minimum_steps"], stopping["patience_steps"] = detail, 20
                options["stopping"] = stopping
            tasks.append(
                {
                    **task,
                    "kind": "pair",
                    "parameters": p.to_dict(),
                    "request_options": options,
                    "relaxation": {"eligibility": mode, "detail_steps": 0},
                }
            )
    plan["tasks"] = cast(list[Task], tasks)
    plan = apply_selection(plan, selection)
    protocol = plan["analysis_protocol"]
    protocol["relaxation"] = {
        "horizon": end,
        "cutoff": cutoff,
        "short": short,
        "late": late,
        "interval": 0.1,
        "smoke": smoke,
        "windows": [0.0, 0.2, 0.5, 1.0] if smoke else [0.0, 2.0, 5.0, 10.0],
    }
    protocol["primary_clock"] = (
        "Signed conditional-mean area on the common grid, own terminal median after stable holds"
    )
    protocol["primary_reference"] = "Own terminal median on the analysis grid using the release_clock sample guard"
    protocol["population_stop_policy"] = (
        "EHK natural stop after the observed split window, otherwise the common horizon"
    )
    protocol["population_max_steps"] = round(end / 0.02)
    protocol["population_claim"] = "Matched conditional loss timing and forward eligibility ablations"
    protocol["uncertainty_unit"] = (
        "Paired whole-process bootstrap conditional on each initial state, seed = bootstrap_seed + initial"
    )
    protocol["measure_stopping"] = "Pair baselines use state_and_energy. Ablations stop at the short horizon."
    return plan
