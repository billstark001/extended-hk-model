"""Labels derived from effective parameters, including inactive StructureRandom noise."""
from experiments.paper.sensitivity.recommender_variants import design
from experiments.paper.sensitivity.recommender_variants.analysis import FACTORIAL_CONTRASTS

LABELS = {
    **{f"OpinionRandom_zeta_{z}_minus_1_noise_{n:g}": f"OpW ζ: {z} − 1, σ={n:g}"
       for z in (4, 16) for n in design.NOISES},
    **{f"OpinionRandom_noise_0.1_minus_0_zeta_{z}": f"OpW σ: .1 − 0, ζ={z}" for z in design.ZETAS},
    **{f"OpinionRandom_interaction_zeta_{z}_minus_1": f"OpW ζ×σ ({z} vs 1)" for z in (4, 16)},
    **{f"StructureRandom_zeta_{z}_minus_1": f"StW ζ: {z} − 1" for z in (4, 16)},
    **{f"OpinionRandom_noise_2_minus_0.1_zeta_{z}": f"OpW σ: 2 − .1, ζ={z}" for z in design.ZETAS},
}
assert set(LABELS) == set(FACTORIAL_CONTRASTS)


def label(name):
    return LABELS.get(name, name)


def labels_for_rows(rows):
    labels = dict(LABELS)
    for arm, block in rows.groupby("arm"):
        factors = block[["recommender", "zeta", "score_noise", "query_noise"]].drop_duplicates()
        if len(factors) != 1:
            raise ValueError(f"ambiguous recommendation configuration: {arm}")
        row = factors.iloc[0]
        if row.recommender == "OpinionRandom":
            labels[arm] = f"OpW ζ={row.zeta:g}, σ={row.score_noise:g}"
        elif row.recommender == "StructureRandom":
            labels[arm] = f"StW ζ={row.zeta:g}"
        elif row.recommender == "Random":
            labels[arm] = "Random"
        else:
            noise = row.query_noise if row.recommender.startswith("Opinion") else row.score_noise
            labels[arm] = f"{row.recommender} σ={noise:g}"
    return lambda name: labels.get(name, name)
