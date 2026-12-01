"""Three-version common-initial-state experiment; no old protocol aliases."""
from dataclasses import dataclass
from itertools import product
import math
from common.io.json import fingerprint

POINTS = ((.005, .005), (.01, .10), (.03, .10), (.05, .05), (.10, .03), (.30, .30))
REPOSTS = (0., .10, .25, .50)
SETTINGS = {'st0': ('StructureM9', 0), 'op0': ('OpinionM9', 0),
            'op2': ('OpinionM9', 2), 'op6': ('OpinionM9', 6)}
BUILDS = ('march', 'pre_fix', 'current')
SEED_NAMESPACE = 'ehk-three-version-audit-v1'


@dataclass(frozen=True)
class AuditTask:
    id: str
    alpha: float
    q: float
    p: float
    setting: str
    replicate: int
    max_steps: int

    def request(self, fixture):
        seed = fingerprint(dict(namespace=SEED_NAMESPACE, replicate=self.replicate, purpose='process'))
        policy, history = SETTINGS[self.setting]
        return dict(schema=1, fixture=fixture, seed1='0x'+seed[:16], seed2='0x'+seed[16:32],
                    alpha=self.alpha, q=self.q, p=self.p, epsilon=.45, policy=policy,
                    history=history, max_steps=self.max_steps, cadence=1)


def tasks(*, replicates=8, max_steps=20000, points=POINTS, reposts=REPOSTS):
    if type(replicates) is not int or replicates < 1 or type(max_steps) is not int or max_steps < 1:
        raise ValueError('positive integer replicates and max_steps required')
    points, reposts = tuple(points), tuple(reposts)
    if not points or len(set(points)) != len(points) or any(point not in POINTS for point in points):
        raise ValueError('select distinct declared alpha/q points')
    if not reposts or len(set(reposts)) != len(reposts) or any(p not in REPOSTS for p in reposts):
        raise ValueError('select distinct declared repost levels')
    return tuple(AuditTask(f'a{a:g}-q{q:g}-p{p:g}-{setting}-r{r:02}', a, q, p, setting, r, max_steps)
                 for (a, q), p, setting, r in product(points, reposts, SETTINGS, range(replicates)))


def fixture(replicate, *, node_count=500, expected_degree=15):
    """One frozen ER graph/opinion bank shared across every condition."""
    import numpy as np
    if type(replicate) is not int or replicate < 0:
        raise ValueError('nonnegative integer fixture replicate required')
    if (type(node_count) is not int or node_count < 2 or type(expected_degree) not in (int,float)
            or not math.isfinite(expected_degree) or not 1 <= expected_degree < node_count):
        raise ValueError('require 1 <= expected_degree < node_count')
    seed = fingerprint(dict(namespace=SEED_NAMESPACE, replicate=replicate, purpose='physical-fixture'))
    rng = np.random.Generator(np.random.PCG64(int(seed, 16)))
    edges = rng.random((node_count, node_count)) < expected_degree/(node_count-1)
    np.fill_diagonal(edges, False)
    return dict(nodes=list(range(node_count)), edges=np.argwhere(edges).tolist(),
                opinions=rng.uniform(-1., 1., node_count).tolist())
