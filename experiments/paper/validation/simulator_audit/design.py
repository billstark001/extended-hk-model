"""Bounded and formal old/corrected-build comparison coordinates."""
from dataclasses import replace
from itertools import product

from ehk.domain import Task
from ehk.micro.scenarios import create_scenario_metadata, reproducible_metadata

POINTS = ((.03, .01), (.03, .03), (.03, .10))
REPOSTS = (0., .50)
POLICIES = ('OpinionM9', 'StructureM9')


def tasks(*, replicates=1, horizon=512):
    if type(replicates) is not int or replicates < 1 or type(horizon) is not int or horizon < 16:
        raise ValueError('positive replicate count and horizon >=16 required')
    output = []
    for (alpha, q), p, policy, repeat in product(POINTS, REPOSTS, POLICIES, range(replicates)):
        name = f'a{alpha:g}-q{q:g}-p{p:g}-{policy}-r{repeat}'
        metadata = create_scenario_metadata(name, influence=alpha, rewiring=q, repost_rate=p,
            recsys_type=policy, post_retain_count=0, max_sim_step=horizon)
        seed = dict(study='ranked-tie-build-audit-v1', alpha=alpha, q=q, replicate=repeat)
        output.append(Task(id=name, metadata=replace(reproducible_metadata(metadata, seed), CheckpointSteps=(0, horizon)),
                           replicate=repeat, sensitivity='core'))
    return tuple(output)
