"""Authenticate the numerical dependencies actually used by saved-array audits."""
from pathlib import Path

from common.io.json import sha


EXECUTED_RECORDED_SOURCES = (
    'src/ehk/metrics/trajectory.py',
    'src/common/numerics/arrays.py',
)


def verify_saved_array_sources(root, recorded):
    """Keep producer hashes as evidence; require exact executed scalar cores.

    The audit reads serialized state arrays. Historical simulation readers,
    task registries and state evaluators are not rerun, so their absence after
    relocation is recorded rather than interpreted as numerical equivalence.
    """
    root = Path(root).resolve()
    missing = set(EXECUTED_RECORDED_SOURCES) - set(recorded)
    if missing:
        raise ValueError(f'saved-array protocol lacks executed source bindings: {sorted(missing)}')
    checks = {}
    for relative, expected in recorded.items():
        path = root / relative
        actual = sha(path) if path.is_file() else None
        required = relative in EXECUTED_RECORDED_SOURCES
        checks[relative] = dict(expected=expected, actual=actual, matches=actual == expected,
            role='executed_scalar_core' if required else 'historical_state_producer_not_executed')
        if required and actual != expected:
            raise ValueError(f'executed saved-array core differs from recorded protocol: {relative}')
    return checks
