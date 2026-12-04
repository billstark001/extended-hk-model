"""Render the frozen two-batch cutoff reference beside its 512-run diagnostic.

Inputs are explicit scientific summary exports and their provenance receipts.
This command neither measures trajectories nor substitutes a newer study.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
import csv
import math
from pathlib import Path

from common.io.latex import RawLatex, count_share, fixed, integer, write_tabular
from experiments.paper.validation.pathway_metrics.threshold_audit import PRIMARY


DIAGNOSTIC_REPORT = "060e392dd4928e94f3e43128b31a56f122ccdd7b9bf4059a195af6b29d219cef"
DIAGNOSTIC_SNAPSHOT = "f6ef250cfcc0425d86ef667f7b8408fa5ecd6812a1d28c91d64bc0bbe85e48e2"
CUTOFFS = (.5, .55, .6, .65, .7)
TABLE_HEADERS = (
    RawLatex("$c$"),
    RawLatex(r"\shortstack{No-history subset\\($n=12{,}285$)}"),
    RawLatex(r"\shortstack{Diagnostic\\($n=512$)}"),
    RawLatex(r"\shortstack{Diagnostic, $\alpha=q$\\Opinion ($n=32$)}"),
    RawLatex(r"\shortstack{Diagnostic, $\alpha=q$\\Structure ($n=32$)}"),
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No scientific summary rows in {path}")
    return rows


def validate_provenance(reference: Iterable[Mapping], diagnostic: Iterable[Mapping]) -> None:
    """Require the paper's two distinct frozen scientific identities."""
    reference, diagnostic = list(reference), list(diagnostic)
    ref = {row["item"]: row["value"] for row in reference}
    diag = {row["property"]: row["value"] for row in diagnostic}
    if len(ref) != len(reference) or len(diag) != len(diagnostic):
        raise ValueError("Duplicate provenance fields")
    expected_ref = {"analysis_id": PRIMARY, "selected_documents": "24566", "matched_kh0": "12285"}
    expected_diag = {
        "report_id": DIAGNOSTIC_REPORT, "source_snapshot_sha256": DIAGNOSTIC_SNAPSHOT,
        "primary_analysis_id": PRIMARY, "planned": "512", "complete": "512",
        "failed": "0", "missing": "0", "preliminary": "False",
    }
    if any(str(ref.get(key)) != value for key, value in expected_ref.items()):
        raise ValueError("Reference provenance is not the frozen data2/data3 cutoff analysis")
    if any(str(diag.get(key)) != value for key, value in expected_diag.items()):
        raise ValueError("Diagnostic provenance is not the complete frozen 512-run report")


def _count(row: Mapping, key: str) -> int:
    value = float(row[key])
    if not math.isfinite(value) or value < 0 or value != int(value):
        raise ValueError(f"Invalid count {key}: {row[key]!r}")
    return int(value)


def _one(rows: list[Mapping], cutoff: float, **selection: str) -> Mapping:
    matches = [row for row in rows if float(row["cutoff"]) == cutoff
               and all(row[key] == value for key, value in selection.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one cutoff row for {cutoff}, {selection}; found {len(matches)}")
    return matches[0]


def _high_count(row: Mapping, n_key: str, expected_n: int) -> int:
    high, low, n = _count(row, "high_n"), _count(row, "low_n"), _count(row, n_key)
    if n != expected_n or high + low != n:
        raise ValueError(f"Cutoff row does not describe its declared {expected_n}-run cohort")
    return high


def table_rows(reference: Iterable[Mapping], diagnostic: Iterable[Mapping]) -> list[list[object]]:
    """Assemble the two reference columns and disjoint equal-parameter strata."""
    reference, diagnostic = list(reference), list(diagnostic)
    rows = []
    for cutoff in CUTOFFS:
        ref = _one(reference, cutoff, cohort="kh0")
        ref_high = _high_count(ref, "n", 12285)
        if not math.isclose(float(ref["high_fraction"]), ref_high / 12285, abs_tol=1e-12):
            raise ValueError("Reference high count and recorded fraction disagree")
        diag = _one(diagnostic, cutoff, dimension="overall", stratum="all")
        diag_high = _high_count(diag, "stratum_n", 512)
        equal_counts = []
        for algorithm in ("OpinionM9", "StructureM9"):
            strata = [_one(diagnostic, cutoff, dimension="algorithm_p_D",
                           stratum=f"{algorithm};p={p:g};D=0") for p in (0., .1, .25, .5)]
            equal_counts.append(sum(_high_count(row, "stratum_n", 8) for row in strata))
        rows.append([fixed(cutoff, 2), count_share(ref_high, 12285), count_share(diag_high, 512),
                     *(integer(value) for value in equal_counts)])
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-cutoffs", type=Path, required=True)
    parser.add_argument("--reference-provenance", type=Path, required=True)
    parser.add_argument("--diagnostic-thresholds", type=Path, required=True)
    parser.add_argument("--diagnostic-provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    validate_provenance(_read_csv(args.reference_provenance), _read_csv(args.diagnostic_provenance))
    path = write_tabular(
        args.output / "tables" / "t_pathway_cutoffs.tex", headers=TABLE_HEADERS,
        rows=table_rows(_read_csv(args.reference_cutoffs), _read_csv(args.diagnostic_thresholds)),
        alignment="lrrrr",
    )
    print(path)


if __name__ == "__main__":
    main()
