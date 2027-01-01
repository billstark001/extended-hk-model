"""Conditional relaxation tables from synthetic lists and cumulative energy budgets."""

from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pytest

from common.experiments.artifacts import DBArtifactCache
from common.storage.documents import DocumentStore
from experiments.paper_theory.evidence.design import design
from experiments.paper_theory.evidence.relaxation_analysis import CONDITION, _scan, aggregate, materialize, model_name
from experiments.paper_theory.evidence.relaxation_figures import _eligibility, select_comparison
from experiments.paper_theory.evidence.selection import ExperimentSelection


def _lists(p, steps, units):
    """J is binary. Only receivers in the first of two occupied cells are eligible."""
    n, bins, k = p["population"], p["bins"], p["degree"]
    eligible = (np.arange(steps) < 100) * (6 * units)
    hist = np.zeros((steps, k + 1))
    hist[:, 0], hist[:, 1] = n - eligible, eligible
    count = np.zeros((100, bins))
    count[:, [0, -1]] = n // 2
    columns = {"j_histogram": hist.ravel(), "cell_count": count.ravel()}
    for key in ("positive_j", "positive_v", "eligible", "list_expected", "sum_j", "sum_j2"):
        values = eligible * (1e-5 / 6) if key == "list_expected" else eligible
        if not key.startswith("sum_"):
            columns[key] = values
        cells = np.zeros_like(count)
        cells[:, 0] = values[:100]
        columns["cell_" + key] = cells.ravel()
    return columns


def _result(task):
    p, branch = task["parameters"], task["branch"]
    micro = task["kind"] == "micro"
    halted = micro and branch == 0
    steps = 120 if halted else round(p["horizon"] / p["alpha"])
    units = (
        1 + 2 * branch if micro else {"finite": 2, "receiver": 3, "edge_stock": 4}[task["relaxation"]["eligibility"]]
    )
    # Branches have different amplitudes and durations. Opinion4 doubles
    # the microscopic duration on both branches. Predictions keep it fixed.
    length = (20 + 40 * branch) * (2 if micro and p["recommender"] == "opinion_random" else 1)
    prefix = "exact_" if micro else ""
    frames = []
    for i in range(steps + 1):
        events = units * min(i, 100)
        loss = 1e-5 * events
        edge_loss = 1e-4 * min(i, 100)
        frames.append(
            {
                "step": i,
                "time": float(i),
                "rewires": events,
                prefix + "node_energy": 0.02 - (0.004 + 0.008 * branch) * min(i / length, 1),
                prefix + "edge_energy": 0.04 - edge_loss,
                "budget_rewire": -loss,
                "budget_motion": loss - edge_loss,
            }
        )
    if micro:
        return {
            "stopping": {"stop_reason": "halt" if halted else "horizon"},
            "frames": frames,
            "relaxation": _lists(p, steps, units),
        }
    return {"pair": {"diagnostics": {"stop_reason": "horizon", "converged": False}, "frames": frames}}


class _Bundle:
    def __init__(self):
        selection = ExperimentSelection(where={"dynamics": ("hk",), "initial": (0,)})
        self.plan = design("smoke_matched_relaxation", selection=selection)
        self.plan["analysis_protocol"]["bootstrap_samples"] = 32
        self.tasks = {t["id"]: t for t in self.plan["tasks"]}
        self.records = {key: {"initial_hash": "same-network"} for key in self.tasks}
        self.manifest = {"records": self.records, "bindings": {"micro": "m", "pair": "p"}}
        self.results = {key: _result(task) for key, task in self.tasks.items()}

    def micro(self, rec, branch):
        return next(
            t
            for t in self.tasks.values()
            if t["kind"] == "micro" and t["parameters"]["recommender"] == rec and t["branch"] == branch
        )

    def dependencies(self, tasks, *, fields):
        return [t["id"] for t in tasks]

    def record(self, task, *, fields):
        assert task["id"] in self.records
        return {"result": self.results[task["id"]]}

    prediction = record

    def analyze(self, tmp_path):
        with DocumentStore(tmp_path / "tables.sqlite") as store:
            (stage,), _ = materialize(self, DBArtifactCache(store), lambda functions: {})
            aggregate(stage, [stage], self.plan, [])
            return {name: list(stage.rows(name)) for name in stage.names()}, stage.get_summary()


def _one(rows, **coordinates):
    (row,) = (row for row in rows if all(row[k] == v for k, v in coordinates.items()))
    return row


def test_clocks_use_conditional_means_and_contrasts_resample_paired_branches(tmp_path):
    bundle = _Bundle()
    tables, draws = bundle.analyze(tmp_path)
    clock = _one(tables["relaxation_clocks"], rec="Random", model="micro")
    # Two linear ramps give clocks 0.2 and 0.6 with amplitudes in ratio 1:3.
    assert clock["processes"] == 2
    assert clock["rho"] == pytest.approx(0.5)
    assert (clock["rho_lo"], clock["rho_hi"]) == pytest.approx((0.2, 0.6))
    change = _one(tables["relaxation_contrasts"], model="micro")
    assert change["drop_valid"] == 32
    factors = _one(tables["relaxation_factors"], model="micro")
    assert factors["initials"] == 1
    assert factors["drop_lo"] == pytest.approx(change["drop_lo"])
    assert _one(tables["forward_means"], model="moving", dynamics=None, initial=None, tau=0.0)["conditions"] == 2
    assert len(tables["eligibility_path_windows"]) == 16
    assert len(tables["forward_error_means"]) == 12
    for row in tables["forward_errors"]:
        assert row["edge_D_lower_bound"] == pytest.approx(row["edge_D"] / 4)
    # All paired bootstrap draws preserve the factor two, even when both
    # draws choose the shorter process. Independent draws would not.
    assert (change["drop_lo"], change["drop"], change["drop_hi"]) == pytest.approx([np.log(2)] * 3)
    for key, value in (("log_node", np.log(2)), ("log_edge", 0), ("drop", np.log(2))):
        np.testing.assert_allclose(draws[key], np.full(32, value), atol=1e-14)
    assert _one(tables["relaxation_errors"], model="moving")["drop"] == pytest.approx(-np.log(2))
    links = tables["relaxation_comparisons"]
    assert len(links) == 2 * 2 * 4
    for link in links:
        micro, pair = (bundle.tasks[link[key]] for key in ("micro_task_id", "pair_task_id"))
        assert micro["kind"] == "micro" and pair["kind"] == "pair"
        assert link["process_seed"] == micro["process_seed"]
        assert micro["parameters"]["recommender"] == pair["parameters"]["recommender"]
    run = _one(tables["relaxation_runs"], rec="Random", model="micro", branch=0)
    assert (run["observed_tau"], run["held_tau"]) == pytest.approx((2.4, 1.6))
    assert run["native_J_R"] == pytest.approx(0.001)
    assert clock["L_R"] == pytest.approx(0.002)
    assert clock["mu_R"] == pytest.approx(1)


def test_signed_area_errors_and_raw_energy_discrepancies_use_different_normalizations(tmp_path):
    tables, _ = _Bundle().analyze(tmp_path)
    rows = tables["relaxation_discrepancies"]
    assert len(rows) == 2 * 2 * 2
    node = _one(rows, rec="Random", model="moving", channel="rho")
    assert node["reference_observed_horizon_tau"] == pytest.approx(2.4)
    assert node["reference_held_duration_tau"] == pytest.approx(1.6)
    assert node["observed_coverage_status"] == "early_stop"
    # The normalized node clock drops from .5 to .2. The residual after
    # tau=1 is a triangle of height .125 and width .2.
    assert node["area_error"] == pytest.approx(-0.3)
    assert node["late_area_error"] == pytest.approx(-0.0125)
    assert node["late_fraction"] == pytest.approx(1 / 24)
    # The raw gap grows from zero at .4 to .004 at 1.2, then stays level.
    assert node["relative_mean_absolute_gap"] == pytest.approx(0.004 * (0.4 + 2.8) / (4 * 0.02))
    assert (node["lower"], node["upper"]) == pytest.approx((0, 0.32))
    edge = _one(rows, rec="Random", model="moving", channel="edge")
    assert edge["area_error"] == pytest.approx(0)
    assert np.isnan(edge["late_fraction"])


def test_per_step_rates_use_differences_but_forward_loss_is_cumulative(tmp_path):
    tables, _ = _Bundle().analyze(tmp_path)
    # Branches accumulate one and three events per update. All five-step
    # averages, including late ones, must use the same per-step increments.
    for row in tables["eligibility_curves"] + tables["eligibility_windows"]:
        assert row["rewires"] == pytest.approx(2 / 60)
        assert row["realized_loss"] == pytest.approx(2e-5)
        assert row["actual"] == pytest.approx(12 / 60)
    finite = _one(tables["forward_errors"], rec="Random", model="moving")
    assert finite["loss_D"] == pytest.approx(0)
    stock = _one(tables["forward_errors"], rec="Random", model="edge_stock")
    last = _one(tables["forward_curves"], rec="Random", model="edge_stock", tau=1)
    # At 50 steps the excess is 50 * 2e-5, relative to .04 initial energy.
    assert last["loss"] == pytest.approx(2.5)
    assert stock["change_loss_D"] == pytest.approx(1.25)
    assert (stock["change_loss_D_lo"], stock["change_loss_D_hi"]) == pytest.approx((0, 1.25))


def test_missing_branch_keeps_coverage_without_partial_conditional_estimates(tmp_path):
    bundle = _Bundle()
    del bundle.records[bundle.micro("random", 1)["id"]]
    tables, draws = bundle.analyze(tmp_path)
    assert not draws
    coverage = _one(tables["relaxation_coverage"], rec="Random", model="micro")
    assert (coverage["planned"], coverage["completed"]) == (2, 1)
    for name in (
        "relaxation_comparisons",
        "eligibility_windows",
        "forward_errors",
        "relaxation_area_errors",
        "relaxation_discrepancies",
    ):
        assert {row["rec"] for row in tables[name]} == {"Opinion4"}
    assert {row["model"] for row in tables["relaxation_contrasts"]} == {"fixed", "moving"}
    assert not tables.get("relaxation_errors")


@pytest.mark.parametrize(
    "invalid,reason",
    [
        ("duplicate", "duplicate process"),
        ("mismatched", "same ordered"),
        ("initial", "initial state"),
        ("stop", "confirmed stop"),
    ],
)
def test_invalid_pairing_or_unverified_extension_is_rejected(tmp_path, invalid, reason):
    bundle = _Bundle()
    task = bundle.micro("opinion_random", 0)
    if invalid == "duplicate":
        task["process_seed"] = bundle.micro("opinion_random", 1)["process_seed"]
    elif invalid == "mismatched":
        task["process_seed"] += 50
    elif invalid == "initial":
        bundle.records[task["id"]]["initial_hash"] = "other-network"
    else:
        bundle.results[task["id"]]["stopping"]["stop_reason"] = "horizon"
    with pytest.raises(ValueError, match=reason):
        bundle.analyze(tmp_path)


@pytest.mark.parametrize(
    "model,field", [("micro", "bins"), ("fixed", "quadrature"), ("moving", "bins"), ("receiver", "quadrature")]
)
def test_policy_and_initial_averages_reject_different_discretizations(tmp_path, model, field):
    bundle = _Bundle()
    task = next(t for t in bundle.tasks.values() if model_name(t) == model)
    if model == "moving":
        task = deepcopy(task)
        assert task["kind"] == "pair"
        task["id"], task["initial"], task["initial_seed"] = "other", 1, 17001
        bundle.tasks["other"] = task
    if field == "bins":
        task["parameters"]["bins"] += 2
    else:
        task["parameters"]["quadrature"] += 2
    with pytest.raises(ValueError, match="grids or closures"):
        bundle.analyze(tmp_path)


def test_coverage_filters_precede_completeness_and_use_the_selected_radius(tmp_path):
    tables, _ = _Bundle().analyze(tmp_path)
    rows = tables["relaxation_coverage"]
    for row in rows:
        row["epsilon"] = 0.2
    rows.extend([dict(row, initial=1, initial_hash="other", completed=0) for row in rows])

    class Data:
        def has(self, name):
            return name in tables

        def rows(self, name, _):
            return tables[name]

    assert not select_comparison(Data(), {})[1]
    selection, methods = select_comparison(Data(), {"initial_hash": "same-network"})
    assert selection == {"epsilon": 0.2, "population": 60, "initial": 0}
    assert methods == {"micro", "fixed", "moving", "receiver", "edge_stock"}
    assert not select_comparison(Data(), {"epsilon": 0.4})[1]


def test_shading_uses_conservative_bound_and_clips_only_the_display():
    times = [0.05, 0.15]
    tables: dict[str, list[dict]] = {
        "eligibility_curves": [{"dynamics": "hk", "initial": 0}],
        "eligibility_means": [
            dict(
                rec=rec,
                conditions=1,
                tau=t,
                actual=0.3,
                finite=0.4,
                edge_stock=0.8,
                receiver=0.5,
                conservative_bound=bound,
            )
            for rec in ("Random", "Opinion4")
            for t, bound in zip(times, (0.75, 1.2))
        ],
        "forward_means": [
            dict(model=model, conditions=2, tau=t, loss=0.0, edge=0.0)
            for model in ("moving", "edge_stock", "receiver")
            for t in (0, 0.2)
        ],
    }
    fig, _ = _eligibility(tables.__getitem__, {"short": 0.2, "windows": [0.0, 0.2]}, 0.4)
    try:
        for ax in fig.axes[:2]:
            band = ax.collections[0].get_paths()[0].vertices
            assert set(band[:, 1]) == {0.75, 1.0}
            assert set(band[band[:, 0] == times[1], 1]) == {1.0}
        assert tables["eligibility_means"][1]["conservative_bound"] == 1.2
    finally:
        plt.close(fig)


def test_uniform_reference_requires_matching_scan_and_both_observed_endpoints():
    study = design("matched_relaxation")
    scan = design("recommendation")
    moving = next(t for t in study["tasks"] if model_name(t) == "moving")
    condition = {k: v for k, v in moving["parameters"].items() if k in CONDITION}
    tasks = [*study["tasks"], *scan["tasks"]]
    clocks = [
        {
            "id": t["id"],
            "recommender": t["parameters"]["recommender"],
            "steepness": t["parameters"]["steepness"],
            "channel": channel,
            "mean_tau": (t["parameters"]["steepness"] if channel == "node" else 1.0) if observed else 100.0,
            "is_observed_endpoint": observed,
        }
        for t in scan["tasks"]
        for channel in ("node", "edge")
        for observed in (False, True)
    ]
    assert _scan(tasks, clocks, condition) == pytest.approx({"log_node": np.log(4), "log_edge": 0})
    assert _scan(tasks, [r for r in clocks if r["steepness"] != 4 or not r["is_observed_endpoint"]], condition) is None
    assert _scan(tasks, clocks, {**condition, "population": 999}) is None
