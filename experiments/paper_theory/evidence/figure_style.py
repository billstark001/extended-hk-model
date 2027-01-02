"""Study colors, labels and exact parameter selection; generic style lives in common.plotting."""

COLORS = ("#555555", "#86b5d8", "#166da8", "#eba981", "#bd4e19")
LABELS = ("Random", "Opinion1", "Opinion4", "Structure1", "Structure4")
RULES = ("hk", "deffuant")
LAYOUTS = (
    "scaling", "recommendation", "matched", "numerical_controls", "response_factors",
    "population_micro", "population_release", "matched_relaxation", "rewiring_eligibility",
    "microscopic_relaxation", "prediction_errors",
)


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


def list_figure_style():
    """Shared typography and spacing for the two single-row list figures."""
    return {
        **publication_style(),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.titlepad": 4,
        "axes.labelpad": 1.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2,
        "legend.frameon": False,
        "legend.borderaxespad": 0,
        "legend.borderpad": 0,
        "legend.labelspacing": 0.44,
        "savefig.bbox": None,
    }


def save_list_figure(fig, stem):
    """Keep the specified full-width canvas and the space for both legends."""
    import matplotlib.pyplot as plt

    from common.plotting.files import save_figure

    stem.parent.mkdir(parents=True, exist_ok=True)
    try:
        save_figure(fig, stem.with_suffix(".pdf"), metadata={"CreationDate": None})
        save_figure(fig, stem.with_suffix(".png"), dpi=180)
    finally:
        plt.close(fig)
    print(stem)
