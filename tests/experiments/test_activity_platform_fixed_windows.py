"""Historical first-128-update estimates from authenticated activity collections."""

import numpy as np
import pandas as pd
import pytest

from common.io.json import atomic_json, read_json, sha
from common.io.tables import write_csv
from ehk.analysis.activity import COLLECTION_SCHEMA, RUN_SCHEMA, write_run
from experiments.paper.main_scan.activity_platform.__main__ import main
from experiments.paper.main_scan.activity_platform.design import POLICIES, declared_slice
from experiments.paper.main_scan.activity_platform.fixed_windows import analyze_fixed_windows

STRUCTURE, OPINION = POLICIES


def _collection(root, records, *, reverse=False, history=0):
    rows = []
    for i, (policy, alpha, q, counts, displacement) in enumerate(records):
        n = len(counts)
        row = dict(
            dataset="batch",
            name=f"run-{i}",
            policy=policy,
            alpha=alpha,
            q=q,
            p=0.0,
            slice=declared_slice(alpha, q),
            history=history,
            observed_len=n,
            T=n,
            horizon=max(n, 128),
        )
        cache = root / f"run-{i}.npz"
        write_run(cache, np.array(counts), np.array(displacement, float), dict(row, nodes=100, schema=RUN_SCHEMA))
        rows.append(dict(row, cache_path=cache.name, cache_sha256=sha(cache)))
    write_csv(root / "selection.csv", rows)
    write_csv(root / "manifest.csv", rows[::-1] if reverse else rows)
    atomic_json(
        root / "collection_complete.json",
        dict(
            schema=COLLECTION_SCHEMA,
            selected=len(rows),
            successful=len(rows),
            failures=[],
            manifest_sha256=sha(root / "manifest.csv"),
            selection_sha256=sha(root / "selection.csv"),
        ),
    )
    return root


def test_fixed_windows_reject_retained_history(tmp_path):
    src = _collection(tmp_path / "input", [(OPINION, 0.05, 0.05, [1], [0.01])], history=2)
    with pytest.raises(ValueError, match="k_h=0"):
        analyze_fixed_windows(src, tmp_path / "analysis")


def test_fixed_windows_use_exact_boundaries_and_keep_short_runs(tmp_path):
    lengths = [1, 15, 16, 63, 64, 127, 128, 129]
    counts = np.repeat([0, 1, 2, 8, 99], [1, 15, 48, 64, 1])
    traces = [(STRUCTURE, 0.05, 0.05, counts[:n], np.full(n, 0.01)) for n in lengths]
    traces.append((OPINION, 0.05, 0.05, np.ones(64), np.zeros(64)))
    src = _collection(tmp_path / "input", traces)
    out = tmp_path / "output"
    main(["fixed-windows", "--input", str(src), "--output", str(out), "--bootstrap", "20"])
    runs = pd.read_csv(out / "run_windows.csv")
    assert len(runs) == 5 * len(traces)
    short = runs[runs.status == "short_record"]
    assert short[["R", "V", "h_inferred", "m_inferred"]].isna().all().all()
    cells = pd.read_csv(out / "cell_windows.csv")
    by_window = cells[(cells.policy == STRUCTURE) & (cells.metric == "R")].set_index(["start", "stop"])
    assert by_window.n.to_dict() == {(0, 1): 8, (0, 16): 6, (16, 64): 4, (64, 128): 2, (0, 128): 2}
    assert (by_window.selected == by_window.n + by_window.short_record).all()
    assert by_window.loc[(0, 1), "mean"] == 0
    assert by_window.loc[(0, 16), "mean"] == pytest.approx(0.01 * 15 / 16)
    assert by_window.loc[(16, 64), "mean"] == pytest.approx(0.02)
    assert by_window.loc[(64, 128), "mean"] == pytest.approx(0.08)
    assert by_window.loc[(0, 128), "mean"] == pytest.approx(counts[:128].mean() / 100)
    assert runs[(runs.start == 64) & (runs.status == "complete")].h_inferred.tolist() == pytest.approx([1.6, 1.6])
    summary = read_json(out / "summary.json")
    later = [row for row in summary["balanced_contrasts"] if row["start"] == 64]
    assert len(later) == 5 and all(row["opinion_over_structure"] is None and row["n_opinion"] == 0 for row in later)
    assert all(row["low"] is None for row in summary["balanced_contrasts"])
    first = {row["metric"]: row for row in summary["balanced_contrasts"] if row["stop"] == 1}
    assert first["R"]["opinion_over_structure"] is None  # zero denominator
    assert first["V"]["opinion_over_structure"] == 0  # zero numerator


def test_fixed_late_ratio_and_joint_bootstrap_follow_sorted_legacy_draws(tmp_path):
    records = []
    for policy, r, v in [(STRUCTURE, 3, 0.001), (STRUCTURE, 7, 0.009), (OPINION, 4, 0.005), (OPINION, 8, 0.007)]:
        records.append((policy, 0.05, 0.05, np.full(128, r), np.repeat([0.002, v], 64)))
    seed, draws = 41, 80
    src = _collection(tmp_path / "input", records, reverse=True)
    out = tmp_path / "output"
    receipt = analyze_fixed_windows(src, out, seed=seed, bootstrap=draws)
    assert receipt["source_manifest"] == "../input/manifest.csv"
    assert all(sha(out / name) == digest for name, digest in receipt["output_sha256"].items())
    contrasts = pd.read_csv(out / "algorithm_contrasts.csv")
    late = contrasts[contrasts.start == 64].set_index("metric")
    assert late.loc["V", "opinion_over_structure"] == pytest.approx(0.006 / 0.005)
    factor = late.loc["ratio_of_mean_R_over_mean_V"]
    assert factor.opinion_over_structure == pytest.approx((0.06 / 0.006) / (0.05 / 0.005))
    # Four earlier windows, each drawing Structure and then Opinion independently.
    rng = np.random.default_rng(seed)
    for _ in range(8):
        rng.integers(2, size=(draws, 2))
    rs, vs = np.array([[0.03, 0.001], [0.07, 0.009]])[rng.integers(2, size=(draws, 2))].mean(axis=1).T
    ro, vo = np.array([[0.04, 0.005], [0.08, 0.007]])[rng.integers(2, size=(draws, 2))].mean(axis=1).T
    assert [factor.low, factor.high] == pytest.approx(np.quantile((ro / vo) / (rs / vs), [0.025, 0.975]))
    with pytest.raises(ValueError, match="nonempty"):
        analyze_fixed_windows(src, out)
    with pytest.raises(ValueError, match="overlaps"):
        analyze_fixed_windows(src, src, overwrite=True)
    (src / "run-0.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="(?i)hash|sha256|digest"):
        analyze_fixed_windows(src, out, overwrite=True)
    assert all(sha(out / name) == digest for name, digest in receipt["output_sha256"].items())


def test_initial_summary_normalizes_before_pooling_slices(tmp_path):
    records = [
        (STRUCTURE, 0.05, 0.05, [5], [0.005]),
        (OPINION, 0.05, 0.05, [5], [0.01]),
        (STRUCTURE, 0.05, 0.1, [10], [0.005]),
        (OPINION, 0.05, 0.1, [20], [0.005]),
    ]
    out = tmp_path / "analysis"
    analyze_fixed_windows(_collection(tmp_path / "input", records), out, bootstrap=40)
    summary = read_json(out / "summary.json")
    factors = {r["slice"]: r["point"] for r in summary["initial_ratios"] if r["metric"] == "initial_activity_factor"}
    assert factors == pytest.approx({"all": 1, "diagonal": 0.5, "antidiagonal": 2})
    assert len(summary["windows"]) == 5
    assert all(r["complete"] == 0 for r in summary["windows"] if r["stop"] > 1)
