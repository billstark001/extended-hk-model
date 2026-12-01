"""Labels owned by this experiment protocol."""

LABELS = {'zeta_at_score_noise_0': 'ζ: 4 − 1, score σ = 0', 'zeta_at_score_noise_2': 'ζ: 4 − 1, score σ = 2', 'score_noise_at_zeta_1': 'Score σ: 2 − 0, ζ = 1', 'score_noise_at_zeta_4': 'Score σ: 2 − 0, ζ = 4', 'interaction': 'ζ effect at σ = 2 − at σ = 0'}


def label(name):
    return LABELS.get(name, name)


def labels_for_rows(rows):
    """Use the actual recorded OpinionRandom factors rather than an arm-name guess."""
    labels = dict(LABELS)
    if "recommender" in rows:
        for arm, block in rows[rows["recommender"] == "OpinionRandom"].groupby("arm"):
            factors = block[["zeta", "score_noise"]].drop_duplicates()
            if len(factors) != 1:
                raise ValueError(f"ambiguous OpinionRandom configuration: {arm}")
            zeta, noise = factors.iloc[0]
            labels[arm] = f"OpinionRandom (ζ={zeta:g}, score σ={noise:g})"
    return lambda name: labels.get(name, name)
