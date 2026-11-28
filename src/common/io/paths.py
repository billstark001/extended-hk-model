"""Output isolation for read-only inputs, including filesystem path aliases."""
from __future__ import annotations

from collections.abc import Iterable
import os
from pathlib import Path

from common.types import PathInput


def path_variants(path: PathInput) -> tuple[Path, ...]:
    """Return lexical and resolved paths without opening any input payload."""
    lexical = Path(os.path.abspath(path))
    resolved = lexical.resolve()
    return tuple(dict.fromkeys((lexical, resolved)))


def reject_output_overlap(output: PathInput, inputs: Iterable[PathInput]) -> None:
    """Reject an output equal to, inside, or containing a protected input."""
    candidates = path_variants(output)
    for source in inputs:
        for protected in path_variants(source):
            if any(candidate.is_relative_to(protected) or protected.is_relative_to(candidate)
                   for candidate in candidates):
                raise ValueError(f"Output overlaps protected input: {source}")
