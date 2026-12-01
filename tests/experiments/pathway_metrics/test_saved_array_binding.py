import pytest

from common.io.json import sha
from experiments.paper.validation.pathway_metrics.saved_array_binding import EXECUTED_RECORDED_SOURCES, verify_saved_array_sources


def test_nonexecuted_historical_sources_can_be_absent_after_relocation(tmp_path):
    recorded = {'experiments/paper/analysis/models.py': 'old-producer'}
    for relative in EXECUTED_RECORDED_SOURCES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('verified scalar core')
        recorded[relative] = sha(path)
    checks = verify_saved_array_sources(tmp_path, recorded)
    assert checks['experiments/paper/analysis/models.py']['actual'] is None
    assert checks['experiments/paper/analysis/models.py']['role'] == 'historical_state_producer_not_executed'
    (tmp_path / EXECUTED_RECORDED_SOURCES[0]).write_text('changed integration')
    with pytest.raises(ValueError, match='executed saved-array core differs'):
        verify_saved_array_sources(tmp_path, recorded)


def test_missing_numerical_evidence_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='lacks executed source bindings'):
        verify_saved_array_sources(tmp_path, {})


def test_explicit_nonrectangular_design_uses_declared_cell_counts():
    from experiments.paper.validation.pathway_metrics.report import coverage, design_cells
    design = dict(alpha_axis=[.03,.1], q_axis=[.01,.03], p_axis=[.1], algorithms=['OpinionM9','StructureM9'],
        cells=[dict(alpha=.03,q=.01,p=.1),dict(alpha=.03,q=.03,p=.1),dict(alpha=.1,q=.03,p=.1)])
    rows = [dict(origin='new', algorithm=algorithm, alpha=alpha, q=q, p=p)
            for algorithm in design['algorithms'] for alpha,q,p in design_cells(design)]
    counts = coverage(rows,design,{('new',str(i)) for i in range(6)})
    assert next(row for row in counts if row['dimension']=='alpha' and row['level']==.03)['selected_n']==4
    assert all(row['missing_or_failed_n']==0 for row in counts)
    design['cells'].append(design['cells'][0])
    with pytest.raises(ValueError,match='unique'):
        design_cells(design)
