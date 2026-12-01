# Intervention effectiveness

| Study | Status | Owning package |
|---|---|---|
| Early/middle/late ordinary algorithm switching, with existing late bridge/filter diagnostics | Implemented | [staged_switching](staged_switching/README.md) |
| Fixed-time versus state-triggered temporary switching, released by the recorded staged gate | Implemented | [timing](timing/README.md) |
| Independent controls for repost production, repost display and algorithm holding/switching | Planned | [Protocol](../../../docs/paper-planned-experiments.md) |

The historical profile names `staged` and `staged_timing` remain frozen data identities. The `recommendation` campaign schedules the implemented staged study and conditionally timing; it does not run recommendation-implementation sensitivity. A changed executable, arm registry or intervention rule requires a new dataset.

Execution, state/RNG pairing, observation storage and contrasts use [shared EHK services](../../../docs/paired-datasets.md). Scientific stages, contrasts, gate criteria, treatment schedules and failure rules remain owned here. Existing late bridge/filter arms combine their content intervention with StructureM9 switching; they do not independently estimate production or display effects under both policies.
