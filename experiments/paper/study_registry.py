"""Scientific ownership for portable paired-study records and their analyses."""

from importlib import import_module
from pathlib import Path

from ehk.domain import read_plan


OWNERS = {
    "staged": "experiments.paper.interventions.staged_switching",
    "staged_timing": "experiments.paper.interventions.timing",
    "recommender_variants": "experiments.paper.sensitivity.recommender_variants",
}


def study_reader(profile):
    """Return the owning reader, including its explicit recorded-plan validator."""
    try:
        owner = OWNERS[profile]
    except KeyError:
        raise ValueError(f"unsupported portable paper study: {profile}") from None
    return import_module(owner + ".analysis").read_study


def study_services(directory):
    """Resolve reader and analyzer without making reusable libraries import studies."""
    profile = read_plan(Path(directory) / "plan.json").profile
    reader = study_reader(profile)
    return reader, import_module(OWNERS[profile] + ".plot").analyze
