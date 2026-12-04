"""Scientific design promoted from the authenticated December 2026 pilot."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from common.experiments.registry import TaskRegistry
from common.io.json import fingerprint

POINTS = (
    (0.005, 0.03),
    (0.005, 0.1),
    (0.01, 0.03),
    (0.01, 0.05),
    (0.01, 0.1),
    (0.03, 0.1),
    (0.03, 0.3),
    (0.05, 0.1),
    (0.05, 0.3),
    (0.1, 0.3),
    (0.1, 0.5),
    (0.3, 1.0),
)
POLICIES = ("StructureM9", "OpinionM9")
HISTORIES = (0, 2, 6)
REPOSTS = (0.0, 0.1, 0.25, 0.5)
SEED_NAMESPACE = "ehk-structure-history-sbp-pilot-20261203-v1"
PROFILES = TaskRegistry({"formal": "formal", "smoke": "smoke"})
METRICS = ("rewiring_events", "normalized_rewiring_time", "subjective_index_auc", "closed_triads")


def make_plan(profile="formal", policies=None):
    """Return a JSON-compatible fixed plan; callers freeze it before collecting."""
    PROFILES.select(profile)
    selected = tuple(policies) if policies is not None else POLICIES
    if not selected or len(selected) != len(set(selected)) or not set(selected).issubset(POLICIES):
        raise ValueError("select distinct StructureM9/OpinionM9 policies")
    smoke = profile == "smoke"
    parameters = dict(
        points=[list(p) for p in ([(0.05, 0.1)] if smoke else POINTS)],
        reposts=[0.5] if smoke else list(REPOSTS),
        histories=list(HISTORIES),
        policies=list(selected),
        replicates=1 if smoke else 6,
        nodes=64 if smoke else 500,
        expected_initial_outdegree=8 if smoke else 15,
        epsilon=0.45,
        recommendations=10,
        noise_std=0.1,
        random_mix_rate=0.1,
        structure_cache=True,
        max_steps=32 if smoke else 20000,
        seed_namespace=SEED_NAMESPACE + ("-formal-smoke" if smoke else ""),
        stable_updates=61,
        maximum_opinion_change_below=1e-7,
        successful_rewires_below=1,
    )
    tasks = []
    for a, q in parameters["points"]:
        for r in range(parameters["replicates"]):
            for p in parameters["reposts"]:
                for policy in selected:
                    for h in HISTORIES:
                        short = "st" if policy == "StructureM9" else "op"
                        tasks.append(
                            dict(
                                id=f"{short}-a{a:g}-q{q:g}-p{p:g}-kh{h}-r{r:02}",
                                policy=policy,
                                alpha=a,
                                q=q,
                                p=p,
                                history=h,
                                replicate=r,
                                max_steps=parameters["max_steps"],
                                fixture_id=f"r{r:02}",
                            )
                        )
    return dict(
        schema=1,
        study="ehk-history-reposting",
        profile=profile,
        parameters=parameters,
        tasks=tasks,
        selection=dict(
            status="exploratory pilot promoted after results; not preregistered",
            design="fixed selected grid, enriched for historical StructureM9 SbP-like outcomes",
            selected_before="Structure pilot simulation; Opinion added subsequently",
            promoted_on="2026-12-04",
            original_selection_date="2026-12-03",
            inference="six independent initial-state blocks across fixed cells; capped outcomes retained",
        ),
    )


def process_seed(parameters, replicate, purpose="process"):
    """Preserve the original pilot seed identity, including its field names."""
    return fingerprint(dict(namespace=parameters["seed_namespace"], replicate=replicate, purpose=purpose))


@lru_cache(maxsize=16)
def _fixture(namespace, replicate, nodes, degree):
    digest = fingerprint(dict(namespace=namespace, replicate=replicate, purpose="physical-fixture"))
    rng = np.random.Generator(np.random.PCG64(int(digest, 16)))
    edges = rng.random((nodes, nodes)) < degree / (nodes - 1)
    np.fill_diagonal(edges, False)
    return dict(
        nodes=list(range(nodes)), edges=np.argwhere(edges).tolist(), opinions=rng.uniform(-1.0, 1.0, nodes).tolist()
    )


def fixture(plan, replicate):
    p = plan["parameters"]
    return _fixture(p["seed_namespace"], replicate, p["nodes"], p["expected_initial_outdegree"])


def request(plan, task):
    """Explicit physical fixture and process seeds consumed by the native adapter."""
    p = plan["parameters"]
    digest = process_seed(p, task["replicate"])
    return dict(
        schema=1,
        fixture=fixture(plan, task["replicate"]),
        seed1="0x" + digest[:16],
        seed2="0x" + digest[16:32],
        alpha=task["alpha"],
        q=task["q"],
        p=task["p"],
        epsilon=p["epsilon"],
        policy=task["policy"],
        history=task["history"],
        max_steps=task["max_steps"],
        cadence=1,
    )
