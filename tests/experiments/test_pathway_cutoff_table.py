"""The paper's cutoff display keeps the two frozen cohorts separate."""

from copy import deepcopy

import pytest

from experiments.paper.validation.pathway_metrics import table


def _summaries():
    reference, diagnostic = [], []
    for cutoff in table.CUTOFFS:
        reference.append(dict(cohort="kh0", cutoff=cutoff, n=12285, high_n=8000,
                              low_n=4285, high_fraction=8000 / 12285))
        diagnostic.append(dict(dimension="overall", stratum="all", cutoff=cutoff,
                               stratum_n=512, high_n=300, low_n=212))
        for algorithm, counts in (("OpinionM9", (1, 2, 3, 4)), ("StructureM9", (0, 1, 0, 1))):
            for p, count in zip((0., .1, .25, .5), counts, strict=True):
                diagnostic.append(dict(dimension="algorithm_p_D", stratum=f"{algorithm};p={p:g};D=0",
                                       cutoff=cutoff, stratum_n=8, high_n=count, low_n=8-count))
    return reference, diagnostic


def _provenance():
    ref = dict(analysis_id=table.PRIMARY, selected_documents="24566", matched_kh0="12285")
    diag = dict(report_id=table.DIAGNOSTIC_REPORT, source_snapshot_sha256=table.DIAGNOSTIC_SNAPSHOT,
                primary_analysis_id=table.PRIMARY, planned="512", complete="512", failed="0",
                missing="0", preliminary="False")
    return ([dict(item=key, value=value) for key, value in ref.items()],
            [dict(property=key, value=value) for key, value in diag.items()])


def test_table_uses_separate_denominators_and_disjoint_repost_strata():
    rows = table.table_rows(*_summaries())
    assert rows == [[f".{int(cutoff*100):02}", "8,000 (65.12%)", "300 (58.59%)", "10", "2"]
                    for cutoff in table.CUTOFFS]


@pytest.mark.parametrize("damage", ("duplicate", "missing_stratum", "wrong_cohort", "wrong_fraction", "bad_count"))
def test_invalid_scientific_summary_is_rejected(damage):
    reference, diagnostic = _summaries()
    if damage == "duplicate":
        reference.append(deepcopy(reference[0]))
    elif damage == "missing_stratum":
        diagnostic.pop(1)
    elif damage == "wrong_cohort":
        reference[0]["n"] = 12288
    elif damage == "wrong_fraction":
        reference[0]["high_fraction"] = .5
    else:
        diagnostic[1]["high_n"] = 9
    with pytest.raises(ValueError):
        table.table_rows(reference, diagnostic)


def test_provenance_requires_both_original_identities():
    reference, diagnostic = _provenance()
    table.validate_provenance(reference, diagnostic)
    diagnostic[0]["value"] = "new-study-report"
    with pytest.raises(ValueError, match="complete frozen 512"):
        table.validate_provenance(reference, diagnostic)
    reference[0]["value"] = "new-reference-analysis"
    with pytest.raises(ValueError, match="frozen data2/data3"):
        table.validate_provenance(reference, _provenance()[1])


def test_cli_writes_only_the_tabular_after_explicit_input_validation(tmp_path):
    import csv

    paths = []
    for name, rows in zip(("reference", "diagnostic", "reference-provenance", "diagnostic-provenance"),
                          (*_summaries(), *_provenance()), strict=True):
        path = tmp_path / f"{name}.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        paths.append(path)
    table.main(["--reference-cutoffs", str(paths[0]), "--diagnostic-thresholds", str(paths[1]),
                "--reference-provenance", str(paths[2]), "--diagnostic-provenance", str(paths[3]),
                "--output", str(tmp_path / "output")])
    output = (tmp_path / "output/tables/t_pathway_cutoffs.tex").read_text()
    assert output.startswith(r"\begin{tabular}{lrrrr}")
    assert r"8,000 (65.12\%) & 300 (58.59\%) & 10 & 2 \\" in output
    assert r"\shortstack{Diagnostic, $\alpha=q$\\Opinion ($n=32$)}" in output
    assert "\\caption" not in output and "\\label" not in output
