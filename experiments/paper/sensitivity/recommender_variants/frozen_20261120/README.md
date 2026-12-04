# Completed implementation-comparison figure configuration

For a scientist starting without observations, use the separate [source-only run/analyze/prepare/compose recipe](../HISTORICAL_DESIGN.md). The commands below reproduce existing archived observations; they are not required to generate the recovered nine-arm scientific design from scratch.

Only publication layout and source identities live here. Observations remain outside Git at `E:/ResearchData/ehk/reproduction/20261202/recommender-variants-20261120`. `sources.json` records compressed and uncompressed input hashes.

The old nine-arm, 496-task comparison uses four OpinionRandom configurations (`zeta=1,4`, score noise `0,2`) and an OpinionM9 plotting reference. It remains a separate scientific design from the current fourteen-arm long-run comparison. Schema-1 composition preserves its five contrasts and publication arrangement; schema 2 retains the current long-run renderer. Their schemas must agree with their respective layout files.

Recreate the saved observations and paired contrasts from the authenticated SQLite summary bundle; no old Python checkout or manuscript checkout is needed:

```powershell
$Variants = 'E:/ResearchData/ehk/reproduction/20261202/recommender-variants-regenerated'
& .venv/Scripts/python.exe -m experiments.paper.sensitivity.recommender_variants.variants_review prepare `
  --design completed-20261120 `
  --bundle E:/ResearchData/ehk/recommendation/20261127-old/bundles/recommender_variants `
  --output $Variants
Copy-Item -LiteralPath experiments/paper/sensitivity/recommender_variants/frozen_20261120/layout.json `
  -Destination "$Variants/layout.json"
& .venv/Scripts/python.exe -m experiments.paper.sensitivity.recommender_variants.variants_review compose `
  --directory $Variants --output E:/ResearchData/ehk/reproduction/20261202/recommender-variants-rendered
```

The publication layout selects the core stratum. To render all saved sensitivity strata, use the layout emitted by preparation. For layout-only changes, compose directly from the external self-contained directory, with an explicit output. Both JSON and gzip-compressed JSON are accepted. Figure manifests record the actual input paths and hashes. No observations or rendered figures are tracked here.
