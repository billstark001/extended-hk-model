"""Scientific cohort, uncertainty and category semantics of publication figures."""

import json
import shutil
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import pytest
from matplotlib.container import ErrorbarContainer

from common.io.json import fingerprint, sha
from common.io.references import resolve_path
from common.storage.documents import DocumentStore, DocumentWriter
from ehk.analysis.storage import read_table, table_fingerprint
from ehk.domain import parse_dataclass
from ehk.metrics.protocol import metric_protocol
from experiments.paper.sensitivity.recommender_variants import design, publication, publication_data
from experiments.paper.validation.pathway_metrics.alignment.contracts import CollectionConfiguration, PathProvenance


@pytest.fixture
def observations():
    rows = []
    peak_counts = [1] * 8 + [2] * 4 + [3, 4, 7, 11]
    for condition_index, condition in enumerate(publication.CONDITIONS):
        for seed in range(16):
            for arm_index, arm in enumerate(design.main_arms()):
                rows.append(
                    dict(
                        task_id=f"condition{condition_index}-seed{seed}",
                        seed=seed,
                        epsilon=condition.epsilon,
                        history=condition.history,
                        arm=arm,
                        I_w=-1 + seed / 10 + arm_index / 100,
                        end_separation=seed / 16,
                        formation_auc=0.5,
                        closed_triads=1000 + seed * 100,
                        opinion_peaks=peak_counts[seed],
                    )
                )
    return pd.DataFrame(rows)


def test_initial_states_are_equal_weight_units_and_intervals_remain_signed(observations):
    metrics, _ = publication.summarize(observations)
    selected = metrics[
        (metrics.epsilon == 0.35)
        & (metrics.history == 0)
        & (metrics.family == "opinion_noise0")
        & (metrics.arm == "Random")
    ]
    pathway = selected[selected.metric == "I_w"].iloc[0]
    # Independent reference: mean of -1,-.9,...,.5; t(15,.975)=2.1314495456.
    expected_half = 2.1314495456 * np.std(np.arange(16) / 10, ddof=1) / 4
    assert pathway.n == 16
    assert pathway["mean"] == pytest.approx(-0.25)
    assert pathway.lower == pytest.approx(-0.25 - expected_half)
    assert pathway.upper == pytest.approx(-0.25 + expected_half)
    constant = selected[selected.metric == "formation_auc"].iloc[0]
    assert constant["mean"] == constant.lower == constant.upper == 0.5
    assert selected[selected.metric == "closed_triads"].iloc[0]["mean"] == 1750


def test_terminal_bars_count_runs_and_merge_all_three_or_more_peak_outcomes(observations):
    _, peaks = publication.summarize(observations)
    for _, bar in peaks.groupby(["epsilon", "history", "family", "level"]):
        by_category = bar.sort_values("peak_category")
        assert by_category["count"].tolist() == [8, 4, 4]
        assert by_category.proportion.tolist() == [0.5, 0.25, 0.25]
        assert by_category["count"].sum() == 16
        assert by_category.proportion.sum() == 1


def test_opinion_noise_panels_share_main_ranked_and_uniform_references(observations):
    metrics, peaks = publication.summarize(observations)
    for table in (metrics, peaks):
        references = table[table.arm.isin(["Random", "Opinion", "OpinionM9"])]
        first = references[references.family == "opinion_noise0"].drop(columns="family").reset_index(drop=True)
        second = references[references.family == "opinion_noise01"].drop(columns="family").reset_index(drop=True)
        pd.testing.assert_frame_equal(first, second)
    assert not set(metrics.arm) & set(design.local_arms())


@pytest.mark.parametrize(
    "damage", ["missing_path", "duplicate_seed", "unmatched_seed", "local_arm", "nonfinite_metric", "invalid_peak"]
)
def test_partial_or_incompatible_cohorts_cannot_silently_change_estimates(observations, damage):
    damaged = observations.copy()
    if damage == "missing_path":
        damaged = damaged.iloc[1:]
    elif damage == "duplicate_seed":
        damaged.loc[0, "seed"] = 1
    elif damage == "unmatched_seed":
        damaged.loc[0, "seed"] = 99
    elif damage == "local_arm":
        damaged.loc[damaged.arm == "Opinion", "arm"] = "OpinionNoise0"
    elif damage == "nonfinite_metric":
        damaged.loc[0, "formation_auc"] = np.nan
    else:
        damaged["opinion_peaks"] = damaged.opinion_peaks.astype(float)
        damaged.loc[0, "opinion_peaks"] = 1.5
    with pytest.raises(ValueError):
        publication.summarize(damaged)


@pytest.mark.parametrize("column,wrong", [("influence", 0.03), ("rewiring", 0.1), ("repost", 0.25)])
def test_other_parameter_cells_are_rejected_even_when_seed_coverage_matches(observations, column, wrong):
    data = observations.assign(influence=0.05, rewiring=0.05, repost=0.1)
    data.loc[0, column] = wrong
    with pytest.raises(ValueError, match="alpha=q"):
        publication.summarize(data)


def test_task_identity_cannot_be_swapped_between_initial_states(observations):
    data = observations.copy()
    selected = data.index[(data.epsilon == 0.35) & data.arm.eq("Random") & data.seed.isin([0, 1])]
    data.loc[selected, "task_id"] = data.loc[selected, "task_id"].to_numpy()[::-1]
    # Every condition/arm still has all 16 seeds; the task-to-seed binding is wrong.
    with pytest.raises(ValueError, match="each matched task"):
        publication.summarize(data)


@pytest.fixture
def derived_path_job(tmp_path, monkeypatch):
    directory = tmp_path / "raw"
    directory.mkdir()
    for name in ("metadata.json", "trajectory.json", "terminal.graph"):
        (directory / name).write_text(f"frozen fixture {name}", encoding="utf-8")
    raw_hashes = {file.name: sha(file) for file in directory.iterdir()}
    identity = PathProvenance(
        "recommender_variants", "fixture-task", "full", "Random", "plan-fixture", "binary-fixture", "raw-fixture"
    )
    path = SimpleNamespace(
        raw_directory=str(directory), end_step=110, identity=identity, task_id=identity.task_id, arm=identity.arm
    )
    # The step-16 point is an exported observation outside the accepted adaptive
    # grid and must not alter the activity clock or formation integral.
    points = [
        SimpleNamespace(step=step, I_s=value) for step, value in [(0, 0), (10, 0.5), (16, 0.1), (30, 1), (110, 1)]
    ]
    saved = SimpleNamespace(
        raw_sha256=raw_hashes,
        result=SimpleNamespace(points=points, evaluation=SimpleNamespace(adaptive_steps=[0, 10, 30, 110])),
    )
    monkeypatch.setattr(publication_data.raw, "_validate_raw", lambda *args: SimpleNamespace(NodeCount=4))
    monkeypatch.setattr(publication_data.raw, "_graph_snapshots", lambda *args: [(110, directory / "terminal.graph")])
    graph = nx.DiGraph([(0, 1), (1, 3), (0, 3), (0, 2), (2, 3)])
    import smp_bindings.model_state

    monkeypatch.setattr(smp_bindings.model_state, "load_gonum_graph_dump", lambda *args, **kwargs: graph.copy())
    return publication_data.PublicationJob(path, saved, "canonical-receipt", "implementation-v1")


@pytest.fixture
def publication_inputs(derived_path_job, monkeypatch):
    collection = CollectionConfiguration(
        1, "preparation-fixture", publication_data.raw._source_configuration(), {}, True, metric_protocol()
    )
    helpers = {"observable_helpers": "a" * 64, "trajectory_integral": "b" * 64, "metric_evaluator": "c" * 64}
    configuration = publication_data.PublicationConfiguration(1, helpers, collection)
    job = replace(derived_path_job, implementation=fingerprint(configuration))
    frame = pd.DataFrame([dict(task_id=job.path.task_id, arm=job.path.arm)])
    source = {
        name: name + "-fixture"
        for name in (
            "plan_fingerprint",
            "preparation_sha256",
            "comparison_sha256",
            "collection_sha256",
            "report_sha256",
            "bundle_manifest_sha256",
        )
    }
    source.update(
        canonical_path_receipts={f"{job.path.task_id}/{job.path.arm}": job.receipt_sha256},
        initialization_seeds=["fixture-seed"],
        unique_paths=1,
    )
    inputs = publication_data.PublicationInputs(frame, source, (job,), configuration, "generation-fixture")
    monkeypatch.setattr(publication_data, "_publication_inputs", lambda *args: inputs)
    return inputs


def test_formation_auc_uses_adaptive_activity_time_and_exact_terminal_triads(derived_path_job):
    result, cached = publication_data._derived_path(derived_path_job)
    # I_s crosses .98 at t=29.2, so the manuscript clock truncates to t_a=29.
    # Integral 0..10: 2.5; 10..29: 19*(.5+.975)/2, then divide by 29.
    expected_auc = (2.5 + 19 * (0.5 + 0.975) / 2) / 29
    assert not cached
    assert result.active_step == 29
    assert result.formation_auc == pytest.approx(expected_auc)
    assert result.formation_auc != pytest.approx((2.5 + 20 * 0.75 + 80) / 110)
    assert result.closed_triads == 2
    assert result.adaptive_points == 4
    assert result.supplemental_points == 0


def test_formation_auc_supplements_only_missing_subjective_values(derived_path_job, monkeypatch):
    import smp_bindings

    job = derived_path_job
    job.receipt.result.points = [point for point in job.receipt.result.points if point.step != 10]
    calls = []

    def subjective(measured, step):
        calls.append(step)
        return 0.5

    record = SimpleNamespace(
        max_step=110, metadata=SimpleNamespace(HKParams=SimpleNamespace(Tolerance=0.45)),
        opinions=None, get_graph=None, directory=job.path.raw_directory,
    )
    monkeypatch.setattr(publication_data.raw, "_raw_sources", lambda directory: job.receipt.raw_sha256)
    monkeypatch.setattr(smp_bindings, "RawSimulationRecord", lambda *args: nullcontext(record))
    monkeypatch.setattr(publication_data._LOCAL, "evaluator", SimpleNamespace(subjective=subjective), raising=False)
    result, cached = publication_data._derived_path(job)
    assert not cached and result.supplemental_points == 1
    assert calls == [10]
    assert result.formation_auc == pytest.approx((2.5 + 19 * (0.5 + 0.975) / 2) / 29)


def test_sqlite_receipts_survive_reopening_and_avoid_recomputation(publication_inputs, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    original, source = publication_data.load_publication_data(tmp_path / "preparation", tmp_path / "metrics", cache)
    assert (cache / "analysis.sqlite").is_file()
    (job,) = publication_inputs.jobs
    with DocumentStore(cache / "analysis.sqlite", readonly=True) as store:
        saved = publication_data._read_receipt(store, job)
        assert isinstance(saved, publication_data.PublicationReceipt)
        assert isinstance(saved.values, publication_data.PublicationValues)
        assert len(list(store.values(publication_data.PUBLICATION_GENERATIONS))) == 1
    assert saved.values.closed_triads == 2
    assert source["cache_generation"] == publication_inputs.generation

    def unexpected_recomputation(*args, **kwargs):
        pytest.fail("valid per-path cache must not recompute its metrics")

    monkeypatch.setattr(publication_data, "calc_active_step", unexpected_recomputation)
    monkeypatch.setattr(publication_data, "get_triads_stats", unexpected_recomputation)
    reused, _ = publication_data.load_publication_data(tmp_path / "preparation", tmp_path / "metrics", cache)
    pd.testing.assert_frame_equal(reused, original)


@pytest.mark.parametrize("tamper", ["payload", "source_hash"])
def test_sqlite_receipt_payload_and_source_hash_tampering_are_rejected(publication_inputs, tmp_path, tamper):
    cache = tmp_path / "cache"
    publication_data.load_publication_data(tmp_path / "preparation", tmp_path / "metrics", cache)
    (job,) = publication_inputs.jobs
    key = publication_data._cache_key(job.path.identity, job.receipt_sha256, job.implementation)
    with DocumentWriter(cache / "analysis.sqlite") as writer:
        document = writer.get(publication_data.PUBLICATION_PATHS, key)
        if tamper == "payload":
            document["values"]["closed_triads"] = 999
        else:
            document["canonical_receipt_sha256"] = "different-canonical-receipt"
        writer.put(publication_data.PUBLICATION_PATHS, key, document)
        writer.seal()
    with pytest.raises(ValueError, match="payload changed|source or numerical identity differs"):
        publication_data.load_publication_data(tmp_path / "preparation", tmp_path / "metrics", cache)


def test_sqlite_cached_metrics_do_not_hide_mutated_raw_sources(publication_inputs, tmp_path):
    cache = tmp_path / "cache"
    publication_data.load_publication_data(tmp_path / "preparation", tmp_path / "metrics", cache)
    directory = publication_inputs.jobs[0].path.raw_directory
    (Path(directory) / "metadata.json").write_text("changed after collection", encoding="utf-8")
    with pytest.raises(ValueError, match="raw source changed"):
        publication_data.load_publication_data(tmp_path / "preparation", tmp_path / "metrics", cache)


def test_normal_loading_ignores_legacy_json_instead_of_using_a_fallback(publication_inputs, tmp_path):
    cache = tmp_path / "cache"
    legacy = cache / "paths"
    legacy.mkdir(parents=True)
    (job,) = publication_inputs.jobs
    key = publication_data._cache_key(job.path.identity, job.receipt_sha256, job.implementation)
    (legacy / f"{key}.json").write_text("not valid JSON", encoding="utf-8")
    frame, _ = publication_data.load_publication_data(tmp_path / "preparation", tmp_path / "metrics", cache)
    assert frame.closed_triads.tolist() == [2]
    with DocumentStore(cache / "analysis.sqlite", readonly=True) as store:
        assert publication_data._read_receipt(store, job).values.closed_triads == 2


@pytest.fixture
def legacy_cache_manifest(publication_inputs, tmp_path):
    legacy = tmp_path / "legacy"
    (legacy / "data/paths").mkdir(parents=True)
    (job,) = publication_inputs.jobs
    values, _ = publication_data._derived_path(job)
    observed = pd.DataFrame([dict(task_id=job.path.task_id, arm=job.path.arm, **asdict(values))])
    observed.to_csv(legacy / "observations.csv", index=False)
    helpers = dict(publication_inputs.configuration.helpers, publication_data="d" * 64)
    implementation = fingerprint(
        dict(schema=1, helpers=helpers, configuration=publication_inputs.configuration.measurement)
    )
    key = publication_data._cache_key(job.path.identity, job.receipt_sha256, implementation)
    (legacy / "data/paths" / f"{key}.json").write_text(
        json.dumps(dict(identity=key, payload_sha256=fingerprint(values), values=asdict(values))), encoding="utf-8"
    )
    manifest = legacy / "render_manifest.json"
    manifest.write_text(
        json.dumps(
            dict(
                schema=1,
                state="complete",
                observations=1,
                source=dict(publication_inputs.source, reader_sha256=helpers),
                data_reader_sha256=helpers["publication_data"],
                files={"observations.csv": sha(legacy / "observations.csv")},
            )
        ),
        encoding="utf-8",
    )
    return manifest


def test_legacy_cache_requires_explicit_authenticated_import(
    publication_inputs, legacy_cache_manifest, tmp_path, monkeypatch
):
    cache = tmp_path / "imported"
    provenance = publication_data.import_json_cache(
        tmp_path / "preparation", tmp_path / "metrics", cache, legacy_cache_manifest
    )
    assert provenance["imported_paths"] == 1
    assert provenance["manifest_sha256"] == sha(legacy_cache_manifest)
    with DocumentStore(cache / "analysis.sqlite", readonly=True) as store:
        assert len(list(store.values(publication_data.PUBLICATION_IMPORTS))) == 1

    def unexpected_recomputation(*args, **kwargs):
        pytest.fail("explicitly imported valid SQLite receipt should be reusable")

    monkeypatch.setattr(publication_data, "get_triads_stats", unexpected_recomputation)
    frame, _ = publication_data.load_publication_data(tmp_path / "preparation", tmp_path / "metrics", cache)
    assert frame.closed_triads.tolist() == [2]


def test_legacy_import_rejects_a_different_canonical_generation(publication_inputs, legacy_cache_manifest, tmp_path):
    manifest = json.loads(legacy_cache_manifest.read_text(encoding="utf-8"))
    manifest["source"]["comparison_sha256"] = "another-comparison"
    legacy_cache_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="legacy source generation differs"):
        publication_data.import_json_cache(
            tmp_path / "preparation", tmp_path / "metrics", tmp_path / "imported", legacy_cache_manifest
        )
    assert not (tmp_path / "imported/analysis.sqlite").exists()


def test_render_reads_committed_sqlite_tables_and_tracks_incomplete_rerenders(observations, tmp_path, monkeypatch):
    output = tmp_path / "figures"
    source = {
        name: name + "-fixture"
        for name in (
            "plan_fingerprint",
            "preparation_sha256",
            "comparison_sha256",
            "collection_sha256",
            "report_sha256",
            "bundle_manifest_sha256",
            "numerical_implementation_fingerprint",
            "cache_generation_fingerprint",
        )
    }

    def load_fixture(preparation, metrics, cache):
        with DocumentWriter(cache / "analysis.sqlite") as writer:
            writer.put("fixture", "receipt", dict(state="complete"))
            writer.seal()
        return observations.copy(), source

    monkeypatch.setattr(publication_data, "load_publication_data", load_fixture)
    table_names = ("observations.csv.gz", "metric_summary.csv.gz", "terminal_peak_proportions.csv.gz")
    reads = []

    def read_committed(directory, name):
        reads.append(name)
        return read_table(directory, name)

    monkeypatch.setattr(publication, "read_table", read_committed)

    def lightweight_figure(frame, name):
        # Figures receive values read from all three committed tables, rather
        # than the pre-commit in-memory aggregation or a CSV export.
        assert reads == list(table_names)
        pd.testing.assert_frame_equal(frame, read_table(output, name))
        return plt.subplots(figsize=(1, 1))

    monkeypatch.setattr(publication, "render_metrics", lambda frame: lightweight_figure(frame, table_names[1]))
    monkeypatch.setattr(publication, "render_terminal_peaks", lambda frame: lightweight_figure(frame, table_names[2]))
    manifest = publication.render(tmp_path / "preparation", tmp_path / "metrics", output)
    assert manifest["state"] == "complete"
    assert manifest["observations"] == 1120
    assert {name: len(read_table(output, name)) for name in table_names} == dict(zip(table_names, (1120, 360, 270)))
    assert manifest["sqlite_tables"] == {name: table_fingerprint(output, name) for name in table_names}
    assert manifest["files"]["analysis.sqlite"] == sha(output / "analysis.sqlite")
    assert manifest["data_cache"]["sha256"] == sha(output / "data/analysis.sqlite")
    for name in table_names:
        exported = output / name.removesuffix(".gz")
        assert exported.is_file() and manifest["files"][exported.name] == sha(exported)
    with DocumentStore(output / "analysis.sqlite", readonly=True) as store:
        receipt = store.get("recommender_publication", "render")
        assert receipt["state"] == "complete"
        assert receipt["sqlite_tables"] == manifest["sqlite_tables"]

    def interrupted_figure(*args):
        raise RuntimeError("interrupted rendering")

    monkeypatch.setattr(publication, "render_metrics", interrupted_figure)
    with pytest.raises(RuntimeError, match="interrupted rendering"):
        publication.render(tmp_path / "preparation", tmp_path / "metrics", output)
    with DocumentStore(output / "analysis.sqlite", readonly=True) as store:
        assert store.get("recommender_publication", "render")["state"] == "running"


def test_metric_lines_separate_weighted_and_ranked_groups_and_leave_random_independent(observations):
    summary, _ = publication.summarize(observations)
    fig, axes = publication.render_metrics(summary)
    try:
        assert axes.shape == (3, 4)
        for ax in axes.flat:
            series = [
                line
                for line in ax.lines
                if line.get_transform() is ax.transData and line.get_linestyle() not in ("None", "none", "", " ")
            ]
            assert len(series) == 10
            weighted = [line for line in series if len(line.get_xdata()) == 3]
            ranked = [line for line in series if len(line.get_xdata()) == 2]
            assert len(weighted) == len(ranked) == 5
            assert [line.get_linestyle() for line in weighted] == ["--", "-", "-.", "-", "-"]
            assert len({weighted[index].get_color() for index in (1, 3, 4)}) == 3
            for line in weighted:
                x = np.asarray(line.get_xdata())
                assert np.array_equal(np.rint(x), [1, 2, 3])
                assert np.all((x > 0.5) & (x < 3.5))
            for weighted_line, ranked_line in zip(weighted, ranked, strict=True):
                x = np.asarray(ranked_line.get_xdata())
                assert np.array_equal(np.rint(x), [4, 5])
                assert np.all(x > 3.5)
                assert ranked_line.get_color() == weighted_line.get_color()
                assert ranked_line.get_linestyle() == weighted_line.get_linestyle()
            references = [container.lines[0] for container in ax.containers if isinstance(container, ErrorbarContainer)]
            assert len(references) == 5
            assert all(len(line.get_xdata()) == 6 and line.get_linestyle() == "None" for line in references)
        assert len(fig.legends) == 1
        assert len(fig.legends[0].get_texts()) == 5
    finally:
        plt.close(fig)


def test_terminal_figure_has_fifteen_panels_with_six_normalized_bars_each(observations):
    _, summary = publication.summarize(observations)
    fig, axes = publication.render_terminal_peaks(summary)
    try:
        assert axes.shape == (5, 3)
        for ax in axes.flat:
            assert len(ax.patches) == 18
            bars = {}
            for rectangle in ax.patches:
                bars.setdefault(round(rectangle.get_x(), 5), []).append(rectangle)
            assert len(bars) == 6
            for stack in bars.values():
                assert sorted(rectangle.get_height() for rectangle in stack) == [0.25, 0.25, 0.5]
                assert max(rectangle.get_y() + rectangle.get_height() for rectangle in stack) == 1
            assert ax.get_ylim() == (0, 1)
        assert len(fig.legends[0].get_texts()) == 3
    finally:
        plt.close(fig)


def test_publication_raw_reader_follows_preparation_relative_copy_from_another_cwd(
    derived_path_job, tmp_path, monkeypatch
):
    old = Path(derived_path_job.path.raw_directory)
    preparation = tmp_path / "copied-preparation"
    directory = preparation / "raw"
    shutil.copytree(old, directory)
    # An intact copied record remains usable even when the old location is wrong.
    (old / "metadata.json").write_text("changed old tree", encoding="utf-8")
    path = SimpleNamespace(**vars(derived_path_job.path))
    path.raw_directory = "raw"
    job = replace(derived_path_job, path=path, raw_base=str(preparation))
    monkeypatch.setattr(publication_data.raw, "_graph_snapshots", lambda actual: [(110, actual / "terminal.graph")])
    import smp_bindings.model_state

    graph = nx.DiGraph([(0, 1), (1, 3), (0, 3), (0, 2), (2, 3)])

    def load(file, **kwargs):
        assert Path(file) == directory / "terminal.graph"
        return graph.copy()

    monkeypatch.setattr(smp_bindings.model_state, "load_gonum_graph_dump", load)
    elsewhere = tmp_path / "unrelated"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    values, cached = publication_data._derived_path(job)
    assert not cached and values.active_step == 29 and values.closed_triads == 2
    (directory / "metadata.json").write_text("changed copied tree", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        publication_data._derived_path(job)


def test_import_audit_keeps_content_identity_after_copy_and_accepts_old_locator_schema(
    publication_inputs, legacy_cache_manifest, tmp_path, monkeypatch
):
    original = tmp_path / "original-layout"
    original.mkdir()
    legacy = original / "legacy"
    shutil.copytree(legacy_cache_manifest.parent, legacy)
    cache = original / "cache"
    first = publication_data.import_json_cache(
        tmp_path / "preparation", tmp_path / "metrics", cache, legacy / "render_manifest.json"
    )
    first = parse_dataclass(publication_data.PublicationImport, first)
    assert first.schema == 2 and first.path_base == "cache"
    assert resolve_path(first.manifest_path, base=cache) == legacy / "render_manifest.json"
    assert not Path(first.manifest_path).is_absolute()
    moved = tmp_path / "different-root"
    shutil.copytree(original, moved)
    (legacy / "render_manifest.json").write_text("wrong original location", encoding="utf-8")
    elsewhere = tmp_path / "different-cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    second = publication_data.import_json_cache(
        tmp_path / "preparation", tmp_path / "metrics", moved / "cache", moved / "legacy/render_manifest.json"
    )
    second = parse_dataclass(publication_data.PublicationImport, second)
    assert second.identity == first.identity
    assert resolve_path(second.manifest_path, base=moved / "cache") == moved / "legacy/render_manifest.json"
    with DocumentStore(moved / "cache/analysis.sqlite", readonly=True) as store:
        assert len(list(store.values(publication_data.PUBLICATION_IMPORTS))) == 1
        assert store.get(publication_data.PUBLICATION_IMPORTS, fingerprint(first.identity)) is not None
    old = asdict(first)
    old.update(schema=1, manifest_path=str(legacy / "render_manifest.json"))
    del old["path_base"]
    saved = parse_dataclass(publication_data.PublicationImport, old)
    assert saved.path_base is None
    mapping = tmp_path / "old-import-map.json"
    mapping.write_text(json.dumps({"schema": 1, "roots": [{"from": str(original), "to": str(moved)}]}), encoding="utf-8")
    monkeypatch.setenv("EHK_PATH_MAP", str(mapping))
    assert resolve_path(saved.manifest_path, base=moved / "cache") == moved / "legacy/render_manifest.json"
    old_key = fingerprint(old)
    with DocumentWriter(moved / "cache/analysis.sqlite") as store:
        store.put(publication_data.PUBLICATION_IMPORTS, old_key, old)
        store.seal()
    publication_data.import_json_cache(
        tmp_path / "preparation", tmp_path / "metrics", moved / "cache", moved / "legacy/render_manifest.json"
    )
    with DocumentStore(moved / "cache/analysis.sqlite", readonly=True) as store:
        assert store.get(publication_data.PUBLICATION_IMPORTS, old_key) == old
        assert len(list(store.values(publication_data.PUBLICATION_IMPORTS))) == 2
