"""Natural completion retains its actual endpoint and final exposure window."""
from dataclasses import replace

import pytest

from ehk.micro.persistent import _validate_summary
from ehk.micro.scenarios import create_scenario_metadata
from tests.experiments.recommendation_fixtures import arm, exposure, point


def summary_fixture(tmp_path):
    metadata = replace(create_scenario_metadata("natural"), NodeCount=3)
    points = (point(0), point(16, counters=replace(exposure(), updates=48)),
              point(29, counters=replace(exposure(), updates=39)))
    observed = arm(endpoints=points, opinions=(0., 0., 0.))
    observed.stop_reason, observed.stopped_at = "halt", 29
    (tmp_path / "trajectory.json").write_text("{}")
    (tmp_path / "finished-test.msgpack").touch()
    return metadata, observed


def test_natural_stop_validates_off_grid_terminal_and_real_window(tmp_path):
    metadata, observed = summary_fixture(tmp_path)
    _validate_summary(observed, metadata, [0, 16, 32, 48], tmp_path, None, fixed_horizon=False)
    with pytest.raises(ValueError, match="incomplete persistent"):
        _validate_summary(observed, metadata, [0, 16, 32, 48], tmp_path, None)


@pytest.mark.parametrize("reason,stop", [("cancelled", 29), ("horizon", 29), ("halt", 49), ("already_finished", 29)])
def test_natural_stop_rejects_incomplete_or_out_of_window_result(tmp_path, reason, stop):
    metadata, observed = summary_fixture(tmp_path)
    observed.stop_reason, observed.stopped_at = reason, stop
    with pytest.raises(ValueError, match="incomplete persistent"):
        _validate_summary(observed, metadata, [0, 16, 32, 48], tmp_path, None, fixed_horizon=False)


def test_natural_stop_does_not_accept_missing_or_wrong_final_window(tmp_path):
    metadata, observed = summary_fixture(tmp_path)
    observed.endpoints[-1].exposure.updates = 0
    with pytest.raises(ValueError, match="denominator"):
        _validate_summary(observed, metadata, [0, 16, 32, 48], tmp_path, None, fixed_horizon=False)
    observed.endpoints = observed.endpoints[:-1]
    with pytest.raises(ValueError, match="incomplete persistent"):
        _validate_summary(observed, metadata, [0, 16, 32, 48], tmp_path, None, fixed_horizon=False)
