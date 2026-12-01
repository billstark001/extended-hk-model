# Sensitivity

[Confidence boundary](confidence_boundary/README.md) owns epsilon selection and its local history-0 check. [Recommendation variants](recommender_variants/README.md) owns long-trajectory implementation comparisons, with a uniform Random baseline, OpinionRandom steepness/noise factors, StructureRandom steepness factors and local noise/epsilon/history controls. It runs at most 20,000 updates or to natural stopping; the 14 main arms plus seven controls at one core cell plan 7,056 trajectories. StructureRandom's current recommendation weights do not use its inherited noise parameter, so no noise factorial is claimed for that implementation.

Algorithm variants, score noise and epsilon are model/mechanism sensitivities. Numerical KDE accuracy belongs to [validation/numerical_measurement](../validation/numerical_measurement/README.md). New seeded profiles use separate output directories and preserve their own frozen scientific identities.
