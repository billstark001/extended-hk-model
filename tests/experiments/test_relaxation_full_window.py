"""Full-window loss accounting and paired, conditional initial-state averages."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from common.experiments.artifacts import ArtifactStage
from common.statistics import bootstrap_weights
from common.storage.documents import DocumentStore
from experiments.paper_theory.evidence import relaxation_analysis as analysis
from theory.relaxation import decomposition as loss


def test_both_splits_share_clocks_and_keep_the_terminal_reference(monkeypatch):
    clock = Mock(wraps=loss.release_clock)
    monkeypatch.setattr(loss, "release_clock", clock)
    t = np.arange(11.0)
    curves = np.stack([10 - t, 10 - t, -0.2 * t])
    other = np.stack([10 - t, (10 - t) ** 2, -t])
    weights = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    early, full = loss.summarize_windows(t, [curves, other], cutoffs=(5, 10), weights=weights)
    assert clock.call_count == 2 * len(weights)
    np.testing.assert_array_equal(early["edge"], full["edge"])
    assert np.all(early["tail_loss"] > 0)
    np.testing.assert_array_equal(full["eta_tail"], 0)
    assert np.all(full["eta_ref"] != 0)
    np.testing.assert_allclose(full["moment_residual"], 0, atol=1e-14)
    base = {k: v[0] for k, v in full.items()}
    opinion = {k: v[-1] for k, v in full.items()}
    delta = loss.full_contrast(base, opinion)
    assert delta["remainder"] == 0
    assert delta["ref"] != 0
    assert delta["balance"] == pytest.approx(0, abs=1e-14)
    # Constant replacement rates have first moments 10 and 50. The tail
    # median is 0.5 for both histories, distinct from the zero endpoint.
    expected = (50 / 99.5 - 10 / 9.5) * np.log(opinion["edge"] / base["edge"]) / delta["d_edge"]
    assert delta["log_replacement"] == pytest.approx(expected)
    assert delta["log_post"] + expected - delta["log_node"] == pytest.approx(-delta["drop"])


def test_full_means_pair_policies_before_averaging_draws_across_initials(tmp_path, monkeypatch):
    protocol = {
        "relaxation": dict(horizon=10, cutoff=5, short=2, interval=1, late=3, windows=[0]),
        "bootstrap_seed": 123,
        "bootstrap_samples": 100,
        "confidence_level": 0.95,
    }
    tasks = [
        {
            "id": (rec, branch),
            "kind": "micro",
            "branch": branch,
            "process_seed": branch,
            "parameters": {"recommender": rec, "steepness": steepness},
            "relaxation": {"eligibility": "observed"},
        }
        for rec, steepness in analysis.POLICIES
        for branch in range(2)
    ]
    bundle = SimpleNamespace(manifest={"records": {t["id"] for t in tasks}})

    def read(bundle, task, md, protocol, grid, stage):
        # The first half has common share .05. Vary the second half so
        # the full-window share increases by .2 for every paired process.
        share = 0.1 + 0.1 * md["initial"] + 0.02 * task["branch"] + 0.2 * (md["rec"] == "Opinion4")
        budget = -0.05 * grid - 2 * (share - 0.05) * np.maximum(grid - 5, 0)
        return np.stack([10 - grid, 10 - grid, budget]), None, grid[-1]

    monkeypatch.setattr(analysis, "_read", read)
    monkeypatch.setattr(analysis, "_eligibility", lambda *args: None)
    with DocumentStore(tmp_path / "tables.sqlite") as store:
        parts, draws = [], []
        for initial in range(4):
            md = {**dict.fromkeys(analysis.CONDITION, 1), "dynamics": "hk", "initial": initial}
            part = ArtifactStage(store)
            analysis._condition(bundle, tasks, md, protocol, part)
            parts.append(part)
            weights = bootstrap_weights(2, {**protocol, "bootstrap_seed": 123 + initial})
            draws.append(0.1 + 0.1 * initial + 0.02 * weights[:, 1])
            assert all(row["w"] == pytest.approx(0.05) for row in part.rows("relaxation_clocks"))
            random, opinion = part.rows("relaxation_full_clocks")
            assert opinion["w"] - random["w"] == pytest.approx(0.2)
            (delta,) = part.rows("relaxation_full_contrasts")
            assert (delta["d_w_lo"], delta["d_w_hi"]) == pytest.approx((0.2, 0.2))
            # Equal clocks give the derivative 1/T_E of the log function.
            expected = delta["d_J_R"] / random["amp_edge"] / random["edge"]
            assert delta["log_replacement"] == pytest.approx(expected)
            assert delta["log_post"] == pytest.approx(-expected)
        stage = ArtifactStage(store)
        stage.concatenate("relaxation_full_contrasts", parts)
        analysis.aggregate(stage, parts, {"analysis_protocol": protocol}, [])
        (mean,) = stage.rows("relaxation_full_means")
        (factors,) = stage.rows("relaxation_factors")
        assert mean["initials"] == 4 and mean["model"] == "micro"
        assert mean["w_random"] == pytest.approx(0.26)
        assert mean["w_opinion"] == pytest.approx(0.46)
        expected_ci = np.quantile(np.mean(draws, axis=0), [0.025, 0.975])
        np.testing.assert_allclose([mean["w_random_lo"], mean["w_random_hi"]], expected_ci)
        assert all(mean[key + "_valid"] == 100 for key in analysis.FULL_MEANS)
        assert "log_replacement" not in factors
        assert all(mean[key] == value for key, value in factors.items())
