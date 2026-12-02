# Frozen-subset bridge analyses

This preserves the earlier uniform-pilot and matched-subset analyses. It reads
completed native SQLite collections and separately supplied cohort certificates.
The paper checkout is not a runtime input. Go remains the measurement owner;
`ehk.bridges.store.Reader`, `ehk.bridges.statistics` and `common` own decoding,
exact window arithmetic, publication and hashing.

The implementation comes from paper stash
`3358e9f710718d44177627e8cb7c32c1ae6d1cbc` (`paper_api/bridge_plots.py`,
`bridge_controlled.py`, `bridge_episodes.py`, `pathway_evidence.py`). Original
blob identities and byte hashes are recorded in `migration_sources.json`.
Module imports and input plumbing changed; the scientific definitions, binning,
matching, censoring checks and certificate semantics are retained. Historical
source receipts retain their old hashes; source relocation does not relabel old
measurements or authorize their resumption with changed native code.

| Command | Retained capability |
|---|---|
| `plot` | Per-run time-weighted bridge-holder means, linear quartiles, equal-run and pooled event rates, native-time and record-normalized curves |
| `controlled` | Fixed dataset/alpha/q/policy/repeat/history contrasts of p=0 with target p, using original first epochs and common native windows |
| `episodes` | Optional episode-integral conservation, observed durations with both censoring directions, conditional risk densities and O/P overlap |

These historical cohorts differ from the current six-point workflow in the
parent directory: they reuse a frozen uniform or matched subset and endpoint
`I_w` labels, use descriptive equal-run distributions and two first-epoch window
alignments, and do not adopt the six-point design, fixed-cell estimators or its
weighted survival analysis. Equal repeat IDs do not certify shared initial
states. Conditioning on completed trajectories does not identify causal effects
of p or pathway. `S` denotes physical support, not automatically qualified bridges.

## Inputs that travel together

`--scan` must contain `scan_manifest.json` with its frozen `selected` rows and
`runs/<dataset>__<run_id>/{metadata.json,results.sqlite}`. Aggregate `plot` and
`controlled` use dense summaries/series; `episodes` additionally requires the
collected episode product. Missing exposure stays NA and measured zero stays zero.
Collection hashes and negative controls are checked by the existing model code.

Supply one of these complete certificate sets explicitly. Preserve their exact
bytes when moving them alongside a collection; do not rewrite embedded historical
paths or source identities to match a new mount.

- Uniform frozen cohort: `--plan sample_plan.json --labels pathway_groups.csv
  --label-receipt pathway_groups_receipt.json`. Receipt hashes must bind the
  exact plan and labels. A selected subset must agree with the frozen design;
  authenticated revision-6 `I_w<.6` is PbS, otherwise SbP, and unauthenticated
  records remain Unknown.
- Matched cohort: `--matched-plan frozen_plan.json
  --matched-identity-receipt physical_source_identity.json`. The passed receipt
  must bind the exact plan, source stat list, formal source fingerprint, terminal
  updates and revision-6 `I_w`. Every selected record must agree with that plan.

No default certificate is read from a sibling repository. These compact
certificates are experiment inputs, not regenerated from simulation payloads
while plotting. For old studies, retain the original certificates when exporting
the source collections to a standalone data bundle.

The original uniform192 and matched24 certificate sets are preserved outside the
code checkout at
`E:/ResearchData/ehk/reproduction/20261202/bridge-fixed-subset/`.
Their source commit, Git blob identities and hashes are recorded in the code's
`certificate_sources.json`; actual plans and receipts are external data.
Uniform192 retains 128 authenticated records and 64 Unknown; matched24 retains
its passed physical-source receipt. Scan SQLite payloads must still be supplied
separately; no certificate input requires the paper checkout.

## Commands

Run from the model checkout using its installed environment. Select the actual
copied or mounted scan directories for `$Scan` and `$MatchedScan`; the paths
below illustrate caller-owned data locations. The certificate paths are the
actual preserved files under `E:/ResearchData`.

```powershell
$Python = './.venv/Scripts/python.exe'
$Scan = 'E:/ResearchData/ehk/frozen-subset/scan'
$MatchedScan = 'E:/ResearchData/ehk/matched24/scan'
$Certificates = 'E:/ResearchData/ehk/reproduction/20261202/bridge-fixed-subset'
$Plan = "$Certificates/uniform192/sample_plan.json"
$Labels = "$Certificates/uniform192/pathway_groups.csv"
$Receipt = "$Certificates/uniform192/pathway_groups_receipt.json"
& $Python -B -m experiments.paper.reposting.natural_evolution.fixed_subset plot `
  --scan $Scan --plan $Plan --labels $Labels --label-receipt $Receipt `
  --output 'E:/ResearchData/ehk/frozen-subset/plots' --rate both --channels U O P S
& $Python -B -m experiments.paper.reposting.natural_evolution.fixed_subset controlled `
  --scan $Scan --plan $Plan --labels $Labels --label-receipt $Receipt `
  --output 'E:/ResearchData/ehk/frozen-subset/controlled' --caps 64 256 1024
& $Python -B -m experiments.paper.reposting.natural_evolution.fixed_subset episodes `
  --scan $MatchedScan --matched-plan "$Certificates/matched24/matched_sample_plan.json" `
  --matched-identity-receipt "$Certificates/matched24/identity_receipt.json" `
  --output 'E:/ResearchData/ehk/frozen-subset/episodes'
```

Use the certificate set belonging to the actual scan. Each command writes SQLite
tables and a receipt; `plot` and `controlled` also write PNG/PDF figures. Add
`--csv` for portable table exports. No command starts simulations or reopens raw
simulation archives. Figure receipts retain `rendered_pending_visual_QA` until
their rendered layout has been inspected.

Validation is in `tests/experiments/test_fixed_subset_*.py`, including collection
conservation, native/normalized bins, zero-safe rendering, common-window origins,
unknown risks, censoring and both certificate adapters.

## Export an independent certificate bundle

`export_certificates` copies the five exact historical inputs from any external
evidence root, verifies every original hash and the scientific certificate
bindings, and records source/exporter provenance. It rejects outputs inside the
model checkout, source/output overlap and conflicting existing output bytes.
It imports no paper module and reads no simulation payload. For an already
standalone bundle:

```powershell
& $Python -B -m experiments.paper.reposting.natural_evolution.fixed_subset.export_certificates `
  --source-root $Certificates --layout bundle `
  --output 'E:/ResearchData/ehk/reproduction/20261202/bridge-fixed-subset-copy'
```

For an external historical archive that retains the original `artifacts/...`
relative paths listed in `certificate_sources.json`, use `--layout archive` and
that archive's root. The source root can be any mounted archive; analysis uses
only the exported bundle and does not need the manuscript repository. The
exporter preserves historical paths and source IDs as read-only evidence.
