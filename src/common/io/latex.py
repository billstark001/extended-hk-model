"""Format publication values and atomically write escaped booktabs tables."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import math
from numbers import Integral, Real
from pathlib import Path
from typing import cast

from common.io.atomic import atomic_path


class RawLatex(str):
    """Explicit LaTeX markup; ordinary table cells are escaped as text."""


def _finite(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("Expected a finite real number")
    return value


def _precision(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("Precision must be a nonnegative integer")
    return int(value)


def fixed(value: float, precision: int, *, leading_zero: bool = False, thousands: bool = False) -> str:
    """Format a finite value at fixed precision, optionally retaining its leading zero."""
    value = _finite(value)
    precision = _precision(precision)
    result = format(value, f"{',' if thousands else ''}.{precision}f")
    if not leading_zero:
        if result.startswith("0."):
            result = result[1:]
        elif result.startswith("-0."):
            result = "-" + result[2:]
    return result


def integer(value: float, *, thousands: bool = False) -> str:
    """Format an exact integer; reject booleans, fractional values and nonfinite values."""
    value = _finite(value)
    result = int(value)
    if result != value:
        raise ValueError("Expected an integer value")
    return format(result, ",d" if thousands else "d")


def mean_sd(mean: float, sd: float, precision: int) -> RawLatex:
    """Format a supplied mean and nonnegative SD in math mode, retaining leading zeros."""
    sd = _finite(sd)
    if sd < 0:
        raise ValueError("Standard deviation must be nonnegative")
    return RawLatex(f"${fixed(mean, precision, leading_zero=True)} \\pm {fixed(sd, precision, leading_zero=True)}$")


def count_share(count: float, total: float, precision: int = 2) -> str:
    """Format a count and its percent share, with a thousands separator in the count."""
    count_text = integer(count, thousands=True)
    integer(total)
    if total <= 0 or count < 0 or count > total:
        raise ValueError("A share requires 0 <= count <= total and total > 0")
    return f"{count_text} ({fixed(100 * count / total, precision, leading_zero=True)}%)"


_ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}


def _cell(value: object) -> str:
    if isinstance(value, RawLatex):
        return value
    if isinstance(value, Real):
        _finite(cast(float, value))
    return "".join(_ESCAPES.get(character, character) for character in " ".join(str(value).split()))


def write_tabular(
    path: str | Path, *, headers: Sequence[object], rows: Iterable[Sequence[object]], alignment: str,
) -> Path:
    """Write a bare booktabs tabular; callers own floats, captions, labels and missing-value notation."""
    if not headers or not alignment or any(column not in "lcr" for column in alignment):
        raise ValueError("Alignment must contain one l, c or r for each header")
    width = len(headers)
    if len(alignment) != width:
        raise ValueError("Alignment width does not match the headers")
    lines = [f"\\begin{{tabular}}{{{alignment}}}", r"\toprule",
             " & ".join(_cell(value) for value in headers) + r" \\", r"\midrule"]
    for index, row in enumerate(rows, start=1):
        if len(row) != width:
            raise ValueError(f"Row {index} has {len(row)} columns; expected {width}")
        lines.append(" & ".join(_cell(value) for value in row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    path = Path(path)
    with atomic_path(path) as temporary:
        temporary.write_text("\n".join(lines), encoding="utf-8")
    return path
