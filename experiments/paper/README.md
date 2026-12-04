# EHK experiments

Experiments are grouped by scientific purpose. A theme can contain several related studies; an independent study can own a top-level directory. Shared execution and analysis live in `src/common` and `src/ehk`, not in another experiment.

| Theme | Implemented studies and readers | Guide |
|---|---|---|
| `main_scan` | Full parameter scan, heatmaps and trajectories | [Main scan](main_scan/README.md) |
| `mechanisms` | Pathway formation and process controls, network organization and closure comparison, force landscapes | [Mechanisms](mechanisms/README.md) |
| `reposting` | Recommendation history × reposting; saved-run bridge dynamics and complete Figure 4 | [Reposting](reposting/README.md) |
| `interventions` | Staged switching and state/fixed timing | [Interventions](interventions/README.md) |
| `sensitivity` | Confidence-boundary selection and recommendation implementation comparisons | [Sensitivity](sensitivity/README.md) |
| `validation` | Pathway diagnostics and alignment, KDE numerical measurement, three-version simulator comparison | [Validation](validation/README.md) |

Start with the [reproduction guide](../../docs/paper-reproduction.md), [entry-point migration](../../docs/paper-entrypoint-migration.md), [shared paired datasets](../../docs/paired-datasets.md), and [architecture](../../docs/architecture.md). Run `python -m experiments.paper.run --help` for simulation profiles and `python -m experiments.paper.analyze --help` for saved-run measurement.

Historical task IDs, saved statistics modes and frozen result schemas remain data identities. They are not import or command aliases. Historical volumes must be selected explicitly; an old drive letter does not identify the current mounted archive. No simulations run when importing an experiment.

Receiver-exposure continuity and production/display interventions remain **planned**. The simulator-build audit prepares a three-version comparison with authenticated common physical initial states and runtime summaries; see [validation](validation/README.md) and the [planned protocol](../../docs/paper-planned-experiments.md) for formal scope.
