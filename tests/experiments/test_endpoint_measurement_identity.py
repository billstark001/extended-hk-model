"""Analysis seeds and peak definitions are explicit, while historical wire evidence stays unchanged."""

import networkx as nx
import pytest

from common.io.json import fingerprint
from ehk.analysis.models import AnalysisOptions, AnalysisProtocol
from ehk.analysis.selection import measurement_protocol
from ehk.analysis.statistics import analysis_protocol
from ehk.domain import to_wire
from ehk.micro.observables import get_last_community_count, get_triads_stats
from experiments.paper.analysis_designs import run_mode


def test_new_analysis_freezes_leiden_seed_and_primary_peak_distance_with_existing_source_hashes():
    primary = analysis_protocol()
    assert primary.leiden_seed == 20261130
    assert primary.opinion_peak_distance == 50
    assert primary.community_partition == "leiden-directed-modularity-v1"
    assert primary.triad_count == "directed-transitive-two-paths-v1"
    assert "src/ehk/analysis/statistics.py" in primary.analysis_sources
    assert "src/ehk/analysis/tasks.py" in primary.analysis_sources
    assert all(len(value) == 64 for value in primary.analysis_sources.values())
    different_seed = analysis_protocol(AnalysisOptions(leiden_seed=1))
    finer_peaks = analysis_protocol(AnalysisOptions(opinion_peak_distance=20))
    assert len({fingerprint(item) for item in (primary, different_seed, finer_peaks)}) == 3
    assert measurement_protocol(primary) != measurement_protocol(different_seed)


def test_old_analysis_is_not_relabelled_with_a_new_seed_or_peak_rule():
    wire = {"opinion_peak_distance": 20, "metadata_source": "original-design"}
    saved = AnalysisProtocol.from_wire(wire)
    assert saved.leiden_seed is None and saved.community_partition is None
    assert saved.opinion_peak_distance == 20
    assert to_wire(saved) == wire


def test_endpoint_community_analysis_preserves_directed_graph_and_forwards_the_frozen_seed(monkeypatch):
    leidenalg = pytest.importorskip("leidenalg")
    graph = nx.DiGraph([(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)])
    seen = []
    original = leidenalg.find_partition

    def partition(graph, partition_type, **options):
        seen.append((graph.is_directed(), graph.ecount(), options["seed"]))
        return original(graph, partition_type, **options)

    class Record:
        max_step = 0

        def get_graph(self, step):
            return graph

    monkeypatch.setattr(leidenalg, "find_partition", partition)
    first = get_last_community_count(Record(), 20261130)
    assert get_last_community_count(Record(), 20261130) == first
    assert seen == [(True, 7, 20261130), (True, 7, 20261130)]


def test_closure_measure_counts_transitive_two_paths_instead_of_directed_cycles():
    transitive = nx.DiGraph([(0, 1), (1, 2), (0, 2)])
    cycle = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    assert get_triads_stats(nx.to_numpy_array(transitive))[0] == 1
    assert get_triads_stats(nx.to_numpy_array(cycle))[0] == 0


def test_local_design_and_measurement_sensitivity_are_visible_in_a_readonly_analysis_preview(tmp_path):
    plan = run_mode("epsilon", None, 1, raw_root=tmp_path / "missing", plan_only=True,
                    design="confidence_boundary_kh0_local", opinion_peak_distance=20, leiden_seed=7)
    assert plan.planned == 300 and plan.design == "confidence_boundary_kh0_local"
    assert plan.opinion_peak_distance == 20 and plan.leiden_seed == 7
    assert all(task.PostRetainCount == 0 for task in plan.tasks)
    with pytest.raises(ValueError, match="does not belong"):
        run_mode("gradation", None, 1, raw_root=tmp_path, plan_only=True, design="closure_comparison")
