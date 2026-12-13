"""Fixed-window raw-energy gaps preserve crossings and strict time coverage."""

import numpy as np
import pytest
from scipy.integrate import trapezoid

from theory.scaling import energy_curve_comparison


def test_l1_gap_retains_crossing_differences_instead_of_signed_cancellation():
    time, reference, values = [0., 1.], np.array([1., 1.]), np.array([0., 2.])
    assert trapezoid(values - reference, time) == 0
    result = energy_curve_comparison(time, reference, time, values, horizon=1.)
    # The two absolute-difference triangles have total area .5, not the
    # unit area obtained by a trapezoid of abs([-1,1]) without its zero.
    assert result["integrated_absolute_gap"] == .5
    assert result["relative_mean_absolute_gap"] == .5
    assert result["terminal_absolute_gap"] == result["maximum_absolute_gap"] == 1.
    assert result["coverage_status"] == "complete"
    assert result["normalization_status"] == "valid"


def test_constant_energy_gap_has_the_expected_raw_units_and_fraction_without_percent_factor():
    result = energy_curve_comparison([0., 4.], [2., 1.], [0., 4.], [3., 2.], horizon=4.)
    assert result["integrated_absolute_gap"] == 4.
    assert result["relative_mean_absolute_gap"] == .5
    assert result["reference_initial_energy"] == 2.
    assert result["comparison_horizon_tau"] == 4.


def test_union_grid_preserves_piecewise_linear_features_and_redundant_samples():
    original = energy_curve_comparison([0., 1., 2.], [2., 1., 2.], [0., 2.], [2., 2.], horizon=2.)
    sampled = energy_curve_comparison([0., .5, 1., 1.5, 2.], [2., 1.5, 1., 1.5, 2.],
                                     [0., .7, 2.], [2., 2., 2.], horizon=2.)
    assert sampled == original
    assert original["integrated_absolute_gap"] == 1.
    assert original["relative_mean_absolute_gap"] == .25
    assert original["terminal_absolute_gap"] == 0.
    assert original["maximum_absolute_gap"] == 1.


def test_requested_common_window_ends_inside_segments_without_using_later_data():
    result = energy_curve_comparison([0., 2., 4.], [2., 2., 2.],
                                     [0., 1., 3.], [2., 3., 100.], horizon=1.)
    assert result["coverage_status"] == "complete"
    assert result["integrated_absolute_gap"] == .5
    assert result["relative_mean_absolute_gap"] == .25
    assert result["terminal_absolute_gap"] == 1.
    assert result["reference_observed_horizon_tau"] == 4.
    assert result["observed_horizon_tau"] == 3.


@pytest.mark.parametrize("reference_end,end", [(1.5, 2.), (2., 1.5), (1.5, 1.5)])
def test_insufficient_window_is_explicit_and_never_truncated_or_filled(reference_end, end):
    result = energy_curve_comparison([0., reference_end], [2., 1.], [0., end], [3., 2.], horizon=2.)
    assert result["coverage_status"] == "insufficient_time_coverage"
    assert result["comparison_horizon_tau"] == 2.
    assert result["reference_observed_horizon_tau"] == reference_end
    assert result["observed_horizon_tau"] == end
    assert result["reference_initial_energy"] == 2.
    for name in ("integrated_absolute_gap", "relative_mean_absolute_gap", "terminal_absolute_gap", "maximum_absolute_gap"):
        assert np.isnan(result[name])


@pytest.mark.parametrize("initial", [0., -1.])
def test_nonpositive_initial_energy_invalidates_only_normalized_metric(initial):
    result = energy_curve_comparison([0., 2.], [initial, initial],
                                     [0., 2.], [initial + 1, initial + 1], horizon=2.)
    assert result["coverage_status"] == "complete"
    assert result["normalization_status"] == "nonpositive_reference_initial_energy"
    assert result["integrated_absolute_gap"] == 2.
    assert np.isnan(result["relative_mean_absolute_gap"])


@pytest.mark.parametrize("horizon", [0., -1., np.nan, np.inf, True, None])
def test_comparison_horizon_must_be_explicit_positive_and_finite(horizon):
    with pytest.raises(ValueError, match="horizon must be finite and positive"):
        energy_curve_comparison([0., 2.], [2., 1.], [0., 2.], [2., 1.], horizon=horizon)


def test_bad_observations_are_not_disguised_as_incomplete_coverage():
    with pytest.raises(ValueError, match="curve must be finite"):
        energy_curve_comparison([0., 2.], [2., 1.], [0., 1.], [2., np.nan], horizon=2.)
    with pytest.raises(ValueError, match="increase strictly"):
        energy_curve_comparison([0., 2.], [2., 1.], [0., 0.], [2., 1.], horizon=2.)


def test_unrepresentable_normalized_gap_is_explicit_without_changing_raw_integral():
    initial = np.nextafter(0., 1.)
    result = energy_curve_comparison([0., 1.], [initial, initial], [0., 1.], [1., 1.], horizon=1.)
    assert result["coverage_status"] == "complete"
    assert result["normalization_status"] == "nonfinite_normalized_gap"
    assert result["integrated_absolute_gap"] == 1.
    assert np.isnan(result["relative_mean_absolute_gap"])


def test_pair_maximum_holds_the_reference_at_its_recorded_last_value():
    result = energy_curve_comparison([0., 1.], [1., 1.], [0., 2.], [1., 3.],
                                     window_policy="pair_max_last_value")
    assert result["comparison_horizon_tau"] == 2.
    assert result["integrated_absolute_gap"] == 2.
    assert result["relative_mean_absolute_gap"] == 1.
    assert result["coverage_status"] == "complete"
    assert result["observed_coverage_status"] == "last_value_extended"
    assert result["reference_held_duration_tau"] == 1.
    assert result["held_duration_tau"] == 0.


def test_pair_maximum_holds_the_candidate_without_rescaling_its_clock():
    result = energy_curve_comparison([0., 2.], [1., 3.], [0., 1.], [1., 2.],
                                     window_policy="pair_max_last_value")
    assert result["comparison_horizon_tau"] == 2.
    assert result["integrated_absolute_gap"] == .5
    assert result["relative_mean_absolute_gap"] == .25
    assert result["reference_observed_horizon_tau"] == 2.
    assert result["observed_horizon_tau"] == 1.
    assert result["reference_held_duration_tau"] == 0.
    assert result["held_duration_tau"] == 1.


def test_equal_pair_endpoints_need_no_last_value_extension():
    result = energy_curve_comparison([0., 2.], [2., 2.], [0., 2.], [2., 3.],
                                     window_policy="pair_max_last_value")
    assert result["observed_coverage_status"] == "complete"
    assert result["reference_held_duration_tau"] == result["held_duration_tau"] == 0.
    assert result["integrated_absolute_gap"] == 1.
    assert result["relative_mean_absolute_gap"] == .25


def test_pair_maximum_policy_rejects_an_explicit_fixed_window():
    with pytest.raises(ValueError, match="selects its horizon"):
        energy_curve_comparison([0., 2.], [2., 2.], [0., 2.], [2., 3.], horizon=1.,
                                window_policy="pair_max_last_value")
