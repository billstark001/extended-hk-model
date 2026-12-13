import numpy as np
import pytest
from scipy.integrate import quad

from theory.release import gompertz_mean, gompertz_survival, mixture_mean, release_clock, stretched_mean
from theory.scaling import curve_distance, residual_area_comparison


@pytest.mark.parametrize("hazard,acceleration", [(1.0, 0.0), (0.08, 0.4), (200.0, 0.001), (1.0, 0.01)])
def test_gompertz_mean_against_scaled_quadrature(hazard, acceleration):
    mean = gompertz_mean(hazard, acceleration)
    # Scale the integration variable so sharp early-time release is resolved.
    numerical = (
        quad(lambda s: float(gompertz_survival([s * mean], hazard, acceleration)[0]), 0, 100, epsabs=1e-11)[0] * mean
    )
    assert mean == pytest.approx(numerical, rel=1e-10)


def test_mean_retains_rebounds_and_long_tail_information():
    time = np.array([0.0, 1.0, 2.0, 3.0, 10.0])
    a = release_clock(time, [1.0, 0.4, 0.1, 0, 0], plateau=0)
    b = release_clock(time, [1.0, 0.4, 0.1, 0.3, 0], plateau=0)
    assert a.t50 == b.t50
    assert b.area > a.area
    assert b.rebound == pytest.approx(0.2)
    assert b.status == "known_plateau"


def test_plateau_status_and_unreleased_tail_are_explicit():
    time = np.linspace(0, 1, 100)
    clock = release_clock(time, np.exp(-time), plateau=0)
    assert clock.area == pytest.approx(1 - np.exp(-1), rel=1e-5)
    assert clock.survival[-1] > 0.3
    assert release_clock(time, np.exp(-time)).status == "endpoint_estimate"
    assert release_clock(time, np.ones_like(time)).status == "weak_release"
    with pytest.raises(ValueError, match="increase strictly"):
        release_clock([0, 0], [1, 0])


def test_stretched_and_mixture_means():
    assert stretched_mean(2.0, 1.0) == pytest.approx(0.5)
    assert stretched_mean(2.0, 2.0) == pytest.approx(np.sqrt(np.pi) / 4)
    assert mixture_mean(0.25, 1.0, 5.0) == 4.0


def test_scaling_uses_common_horizon_without_clamping():
    distance = curve_distance([0, 1, 2], [1, 0.5, 0], [0, 1], [1, 0.5])
    assert distance["relative_max"] == 0
    assert distance["horizon"] == 1


def test_residual_area_change_is_invariant_to_independent_energy_offsets():
    time = np.linspace(0., 80., 1001)
    reference, values = np.exp(-time / 4), np.exp(-time / 7)
    result = residual_area_comparison(time, reference, time, values)
    shifted = residual_area_comparison(time, reference + .3, time, values + 2.)
    assert shifted == pytest.approx(result, rel=1e-12, abs=1e-12)
    assert result["mean_tau"] > result["reference_mean_tau"]
    assert result["mean_relative_change"] == pytest.approx(.75, rel=.01)


def test_residual_area_change_retains_a_late_cluster_merger():
    time = np.linspace(0., 100., 1001)
    separate_clusters = .6 + .4 * np.exp(-time / 2)
    merged_clusters = separate_clusters - .4 * np.clip((time - 40) / 10, 0, 1)
    assert np.array_equal(separate_clusters[time <= 40], merged_clusters[time <= 40])
    result = residual_area_comparison(time, separate_clusters, time, merged_clusters)
    assert result["reference_mean_tau"] == pytest.approx(2., rel=.001)
    assert result["mean_tau"] > 10 * result["reference_mean_tau"]
    assert result["mean_relative_change"] > 9


def test_residual_area_change_uses_separate_observed_endpoints_without_extrapolation():
    reference_time, time = [0., 1., 2.], [0., 2., 4.]
    energy = [1., .5, 0.]
    result = residual_area_comparison(reference_time, energy, time, energy)
    assert result == {"reference_mean_tau": 1., "mean_tau": 2., "mean_relative_change": 1.}
    assert curve_distance(reference_time, energy, time, energy)["horizon"] == 2.


@pytest.mark.parametrize("reference", [[1., 1., 1.], [1., -.5, 0.], [1., -1., 0.]])
def test_residual_area_relative_change_has_no_nonpositive_or_undefined_denominator(reference):
    result = residual_area_comparison([0., 1., 2.], reference, [0., 1., 2.], [1., .5, 0.])
    assert not result["reference_mean_tau"] > 0
    assert result["mean_tau"] == 1.
    assert np.isnan(result["mean_relative_change"])


def test_residual_area_invalid_release_is_nan_but_malformed_input_is_rejected():
    result = residual_area_comparison([0., 1., 2.], [1., .5, 0.], [0., 1., 2.], [1., 1., 1.])
    assert result["reference_mean_tau"] == 1.
    assert np.isnan(result["mean_tau"]) and np.isnan(result["mean_relative_change"])
    with pytest.raises(ValueError, match="curve must be finite"):
        residual_area_comparison([0., 1.], [1., 0.], [0., 1.], [1., np.nan])
