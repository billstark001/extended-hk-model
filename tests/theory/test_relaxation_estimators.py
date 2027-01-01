"""Synthetic histories exercise the signed clocks and matched conditional estimators."""

import numpy as np
import pytest

from common.statistics import bootstrap_weights
from theory.relaxation import align, analysis_grid, contrast, cumulative_area, forward_errors, summarize
from theory.release import release_clock


def test_alignment_preserves_terminal_budget_and_requires_a_real_stop():
    tau = analysis_grid(480.0)
    assert len(tau) == 4802
    np.testing.assert_allclose(tau[:4], [0, 0.02, 0.1, 0.2])
    np.testing.assert_allclose(tau[-480:], np.arange(4321, 4801) / 10)
    # Natural stop at step 8, between two display samples.
    times = np.arange(9) * 0.02
    args = (tau, times, 1 - times, 2 - times, -times / 2)
    with pytest.raises(ValueError, match="confirmed stop"):
        align(*args)
    result = align(*args, stopped=True)
    np.testing.assert_allclose(result[:, 2], [0.90, 1.90, -0.05])
    np.testing.assert_allclose(result[:, 3], [0.84, 1.84, -0.08])
    np.testing.assert_array_equal(result[:, -1], result[:, 3])
    with pytest.raises(ValueError, match="interior"):
        align(tau, *(np.delete(v, 5) for v in args[1:]), stopped=True)
    with pytest.raises(ValueError, match="whole numbers"):
        analysis_grid(0.05)


def test_signed_split_on_irregular_grid_with_rebound_and_nontrivial_reference():
    tau = np.array([0.0, 0.1, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    node = np.linspace(11, 2, len(tau))
    edge = np.array([12, 9, 9.5, 7, 6, 5, 4, 3, 2, 1])
    budget = np.array([0.0, -1.0, -2.0, -3.0, -4.0, -5.0, -5.0, -5.0, -5.0, -5.0])
    curves = np.stack([node, edge, budget])
    row = summarize(tau, curves, cutoff=1, late=2)
    # Before K=1 the post-replacement losses are 2 and -1.5.
    assert row["w"] == pytest.approx(2 / 2.5)
    assert row["mu_R"] == pytest.approx((0.05 + 0.55) / 2)
    assert row["mu_M"] == pytest.approx((2 * 0.05 - 1.5 * 0.55) / 0.5)
    assert row["gap"] < 0
    assert row["c_edge"] == 1.5 and row["eta_ref"] != 0
    assert row["tail_loss"] == 8.5 and row["eta_tail"] != 0
    assert row["moment_residual"] == pytest.approx(0, abs=1e-13)
    assert row["w"] * row["mu_R"] + (1 - row["w"]) * row["mu_M"] + row["eta"] == pytest.approx(row["edge"])
    areas = cumulative_area(tau, curves)
    np.testing.assert_allclose(areas[:, -1], [row["rho"], row["edge"]])
    np.testing.assert_allclose(areas[:, -1] - areas[:, 3], [row["rho_late"], row["edge_late"]])
    # Later replacement activity cannot change the early split.
    curves[2, 3:] = -2
    assert summarize(tau, curves, cutoff=1, late=2) == row


def test_bootstrap_on_raw_conditional_means_preserves_contrast_identities():
    t = analysis_grid(4.0)
    base = np.array(
        [
            [np.exp(-t), 2 * np.exp(-t), -0.5 * (1 - np.exp(-t))],
            [3 * np.exp(-t / 3), 2 * np.exp(-t / 2), -0.7 * (1 - np.exp(-t))],
        ]
    )
    opinion = base.copy()
    opinion[:, 0] = np.exp(-t / 4)
    opinion[:, 1] = 2 * np.exp(-t / 3)
    opinion[:, 2] = -1.2 * (1 - np.exp(-t / 2))
    weights = bootstrap_weights(2, {"bootstrap_samples": 130, "bootstrap_seed": 7})
    a, b = [summarize(t, curves, cutoff=2, late=1, weights=weights) for curves in (base, opinion)]
    expected = [release_clock(t, y).area for y in weights @ base[:, 0]]
    np.testing.assert_allclose(a["rho"], expected)
    point = summarize(t, base, cutoff=2, late=1)
    assert point["rho"] == pytest.approx(release_clock(t, base[:, 0].mean(axis=0)).area)
    assert point["rho"] != pytest.approx(np.mean([release_clock(t, y).area for y in base[:, 0]]))
    change = contrast(a, b)
    np.testing.assert_allclose(change["balance"], 0, atol=1e-13)
    np.testing.assert_allclose(change["drop"], change["log_node"] - change["log_edge"], atol=1e-13)
    np.testing.assert_allclose(change["drop"], a["Delta"] - b["Delta"])
    np.testing.assert_allclose(contrast(b, a)["timing_R"], -change["timing_R"])


def test_zero_losses_and_invalid_windows_are_explicit():
    t = np.arange(5)
    curves = np.array([np.ones(5), 5 - t, np.zeros(5)])
    row = summarize(t, curves, cutoff=2)
    assert row["w"] == 0 and row["mu_M"] == 1
    assert np.isnan(row["rho"]) and np.isnan(row["Delta"])
    assert np.isnan(row["mu_R"]) and np.isnan(row["gap"])
    assert np.isnan(cumulative_area(t, curves)[0]).all()
    with pytest.raises(ValueError, match="cutoff"):
        summarize(t, curves, cutoff=2.5)
    with pytest.raises(ValueError, match="weights"):
        summarize(t, curves, cutoff=2, weights=[0.5])
    with pytest.raises(ValueError, match="start at zero"):
        summarize(t, curves + 1, cutoff=2)


def test_forward_discrepancies_separate_signed_errors_and_absolute_areas():
    t = np.array([0, 1, 2])
    actual = np.array([[1.0, 1.0, 1.0], [4.0, 3.0, 2.0], [0.0, -0.2, -0.3]])
    prediction = np.array([[1.0, 1.5, 0.5], [3.0, 4.0, 1.0], [0.0, -0.4, -0.7]])
    stats, signed = forward_errors(t, actual, prediction)
    # Two interior crossings. Absolute area is half the endpoint magnitude.
    assert stats["edge_D"] == 12.5
    assert stats["edge_bias"] == 0
    assert stats["loss_D"] == pytest.approx(5)
    assert stats["loss_bias"] == pytest.approx(5)
    np.testing.assert_allclose(signed["edge"], [-25, 25, -25])
    np.testing.assert_allclose(signed["loss"], [0, 5, 10])
    np.testing.assert_allclose(signed["rho"], [0, 50, -50])
    # Resampling must replace the denominator with the new mean's initial energy.
    paths = np.stack([actual, 2 * actual])
    rows, errors = forward_errors(t, paths, prediction, weights=[[1, 0], [0.5, 0.5]])
    for i, reference in enumerate([actual, paths.mean(0)]):
        expected, histories = forward_errors(t, reference, prediction)
        for key in expected:
            assert rows[key][i] == pytest.approx(expected[key])
        for key in histories:
            np.testing.assert_allclose(errors[key][i], histories[key])
