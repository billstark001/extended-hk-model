#!/usr/bin/env python3
"""Regenerate exact Matplotlib Computer Modern formula outlines.

Run with the model repository's Python environment, e.g.:
  .venv/bin/python experiments/paper/mechanisms/pathway_formation/illustrations/scripts/build-math.py

The generated JSON is versioned, so the ordinary standalone HTML build needs
neither Python nor Matplotlib. Paths retain the MathText baseline and nominal
100-point font size. SVG applies its y-axis inversion at drawing time.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib as mpl
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath, TextToPath


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "src" / "math-data.json"


def path_d(path: MplPath) -> str:
    """Emit SVG path commands without changing MathText coordinates."""
    commands = []
    letters = {
        MplPath.MOVETO: "M",
        MplPath.LINETO: "L",
        MplPath.CURVE3: "Q",
        MplPath.CURVE4: "C",
    }
    for points, code in path.iter_segments(curves=True, simplify=False):
        if code == MplPath.CLOSEPOLY:
            commands.append("Z")
        elif code in letters:
            numbers = " ".join(format(float(value), ".8f").rstrip("0").rstrip(".") or "0" for value in points)
            commands.append(letters[code] + numbers)
        elif code != MplPath.STOP:
            raise ValueError(f"Unexpected Matplotlib path code: {code}")
    return " ".join(commands)


def main() -> None:
    formulas = {
        "I_p": (r"I_p", "I subscript p"),
        "I_h": (r"I_h", "I subscript h"),
        "R/V": (r"R/V", "R divided by V"),
        "V/R": (r"V/R", "V divided by R"),
        "p=0": (r"p=0", "p equals zero"),
        "p>0": (r"p>0", "p greater than zero"),
        "x_j=0": (r"x_j=0", "bridge opinion x subscript j equals zero"),
        "x_j=0.55": (r"x_j=0.55", "holder opinion x subscript j equals 0.55"),
        "tau=0": (r"\tau(a)=0", "post opinion tau of a equals zero"),
    }
    for value in [*range(65, 96), 11, *range(25, 41)]:
        number = f"{value / 100:.2f}"
        formulas[f"tau={number}"] = (rf"\tau(a)={number}", f"post opinion tau of a equals {number}")

    entries = {}
    # Match common.plotting.setup_paper_params: serif text and cm math.
    with mpl.rc_context({"font.family": "serif", "mathtext.fontset": "cm", "text.usetex": False}):
        prop = FontProperties(family="serif", size=100, math_fontfamily="cm")
        converter = TextToPath()
        for key, (tex, label) in formulas.items():
            expression = f"${tex}$"
            path = TextPath((0, 0), expression, size=100, prop=prop, usetex=False)
            width, height, descent = converter.get_text_width_height_descent(expression, prop, ismath=True)
            entries[key] = {
                "d": path_d(path), "width": width, "height": height, "descent": descent,
                "tex": expression, "label": label,
            }

    fonts = Path(mpl.get_data_path()) / "fonts" / "ttf"
    entries["_meta"] = {
        "generator": "Matplotlib TextPath / Computer Modern MathText",
        "matplotlib": mpl.__version__, "nominal_size": 100, "baseline": 0,
        "font_sha256": {name: hashlib.sha256((fonts / name).read_bytes()).hexdigest()
                        for name in ["cmmi10.ttf", "cmr10.ttf", "cmsy10.ttf"]},
    }
    OUTPUT.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(formulas)} formulas to {OUTPUT}")


if __name__ == "__main__":
    main()
