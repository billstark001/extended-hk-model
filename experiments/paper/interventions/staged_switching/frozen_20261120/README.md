# Completed staged-study figure configuration

This directory contains publication layout and source identities, not observations. The self-contained plotting input is outside Git at `E:/ResearchData/ehk/reproduction/20261202/staged-20261120`. `sources.json` identifies its compressed bytes and the uncompressed JSON. The three figures describe the completed 496-task checkpoint study; they are separate from current natural-evolution holder bridges.

Rebuild plotting observations from the authenticated SQLite summary bundle, then apply this publication layout. Run from the model repository:

```powershell
$Staged = 'E:/ResearchData/ehk/reproduction/20261202/staged-regenerated'
& .venv/Scripts/python.exe -m experiments.paper.interventions.staged_switching.manuscript prepare `
  --bundle E:/ResearchData/ehk/recommendation/20261127-old/bundles/staged --output $Staged
Copy-Item -LiteralPath experiments/paper/interventions/staged_switching/frozen_20261120/layout.json `
  -Destination "$Staged/layout.json"
& .venv/Scripts/python.exe -m experiments.paper.interventions.staged_switching.manuscript compose `
  --directory $Staged --output E:/ResearchData/ehk/reproduction/20261202/staged-rendered
```

For layout-only changes, compose directly from the external self-contained input directory. Both ordinary JSON and gzip-compressed JSON are accepted. No source study, raw trajectory or manuscript checkout is opened by composition. Figure manifests identify the actual input paths and hashes even when output is separate. New observations are written only to the explicit output directory.
