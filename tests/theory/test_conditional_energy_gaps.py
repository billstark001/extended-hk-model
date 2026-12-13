"""Energy discrepancy estimates compare a resampled mean, not random paths."""

import numpy as np
import pytest

from theory.energy_statistics import conditional_energy_gap_statistics
from theory.scaling import energy_curve_comparison


def test_conditional_mean_gap_is_not_the_average_process_gap():
    time = [0., 1., 2.]
    paths = [[1., 0., 0.], [1., 1., 0.]]
    prediction = [1., .5, 0.]
    weights = [[1., 0.], [.5, .5], [0., 1.], [.5, .5]]
    result, samples = conditional_energy_gap_statistics(time, paths, time, prediction, weights)
    assert result["relative_mean_absolute_gap"] == 0
    assert samples == pytest.approx([.25, 0., .25, 0.])
    individual = [energy_curve_comparison(time, path, time, prediction, window_policy="pair_max_last_value")
                  ["relative_mean_absolute_gap"] for path in paths]
    assert np.mean(individual) == pytest.approx(.25)
    assert result["lower"] == 0 and result["upper"] == pytest.approx(.25)
    assert result["valid_fraction"] == 1 and result["bootstrap_valid_samples"] == 4


def test_fraction_and_bootstrap_quantiles_use_the_complete_mean_curves():
    time = [0., 1., 2.]
    paths = [[1., .8, .1], [1., .4, .1]]
    weights = [[1., 0.], [.5, .5], [0., 1.]]
    result, samples = conditional_energy_gap_statistics(time, paths, time, [1., .2, .1], weights,
                                                       confidence=.8)
    assert result["relative_mean_absolute_gap"] == pytest.approx(.2)
    assert result["integrated_absolute_gap"] == pytest.approx(.4)
    assert samples == pytest.approx([.3, .2, .1])
    assert result["lower"] == pytest.approx(.12) and result["upper"] == pytest.approx(.28)
    assert result["reference_initial_energy"] == 1
    assert result["reference"] == "conditional_microscopic_mean"


@pytest.mark.parametrize("reference_time,prediction_time,reference_held,held", [
    ([0., 1.], [0., 2.], 1., 0.),
    ([0., 2.], [0., 1.], 0., 1.),
])
def test_observation_windows_keep_their_last_value_extension_metadata(
    reference_time, prediction_time, reference_held, held,
):
    result, samples = conditional_energy_gap_statistics(
        reference_time, [[1., 1.], [1., 1.]], prediction_time, [0., 0.], [[1., 0.], [0., 1.]],
    )
    assert result["comparison_horizon_tau"] == 2
    assert result["relative_mean_absolute_gap"] == 1 and samples == pytest.approx([1., 1.])
    assert result["integrated_absolute_gap"] == 2
    assert result["reference_held_duration_tau"] == reference_held
    assert result["held_duration_tau"] == held
    assert result["observed_coverage_status"] == "last_value_extended"


def test_zero_initial_reference_preserves_absolute_gap_and_reports_invalid_fraction():
    result, samples = conditional_energy_gap_statistics(
        [0., 2.], [[0., 0.], [0., 0.]], [0., 2.], [1., 1.], [[1., 0.], [0., 1.]],
    )
    assert result["integrated_absolute_gap"] == 2
    assert np.isnan(result["relative_mean_absolute_gap"]) and np.isnan(samples).all()
    assert result["normalization_status"] == "nonpositive_reference_initial_energy"
    assert result["valid_fraction"] == result["bootstrap_valid_samples"] == 0
    assert result["lower"] is result["upper"] is None


def test_a_single_process_has_no_estimated_process_uncertainty_interval():
    result, samples = conditional_energy_gap_statistics(
        [0., 1., 2.], [[1., .5, 0.]], [0., 1., 2.], [1., 0., 0.], [[1.], [1.]],
    )
    assert result["relative_mean_absolute_gap"] == pytest.approx(.25)
    assert samples == pytest.approx([.25, .25])
    assert result["lower"] is result["upper"] is None
    assert result["processes"] == 1


def test_fixed_window_without_coverage_does_not_generate_a_fake_interval():
    result, samples = conditional_energy_gap_statistics(
        [0., 1.], [[1., 0.], [1., .5]], [0., 2.], [1., 0.], [[1., 0.], [0., 1.]],
        window_policy="common_observed", horizon=2.,
    )
    assert result["coverage_status"] == "insufficient_time_coverage"
    assert result["valid_fraction"] == 0 and np.isnan(samples).all()
    assert result["lower"] is result["upper"] is None


@pytest.mark.parametrize("weights", [[], [[1.]], [[-.1, 1.1]], [[.5, .6]], [[np.nan, 1.]]])
def test_invalid_process_resampling_contract_is_rejected(weights):
    with pytest.raises(ValueError, match="weights"):
        conditional_energy_gap_statistics([0., 1.], [[1., 0.], [1., .5]], [0., 1.], [1., 0.], weights)
