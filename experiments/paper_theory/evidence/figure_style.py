"""Study colors, labels and exact parameter selection; generic style lives in common.plotting."""

COLORS = ("#555555", "#86b5d8", "#166da8", "#eba981", "#bd4e19")
LABELS = ("Random", "Opinion1", "Opinion4", "Structure1", "Structure4")
RULES = ("hk", "deffuant")


def publication_style():
    """Use the manuscript's shared typeface, point sizes and strokes."""
    return {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "figure.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "lines.linewidth": 0.85,
        "lines.markersize": 3.0,
        "lines.markeredgewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
    }


def matches(row, **values):
    return all(row[k] == v for k, v in values.items())
