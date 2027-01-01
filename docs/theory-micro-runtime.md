# Theory microscopic runtime

The theory executable adapts the public SMP runtime to the theory experiment contract. SMP owns microscopic model construction, recommendation, opinion updates, rewiring, random streams and native checkpoints. The theory adapter owns the initial-state design, requested observations and their transport.

| Responsibility | Implementation |
| --- | --- |
| Microscopic initialization and stepping | SMP `Scenario.InitFromState` and `Scenario.Step`, called from [micro.go](../experiments/paper_theory/runtime/engine/micro.go) |
| Fixed-out-degree graph, split initialization streams and separately seeded processes | [micro_initial.go](../experiments/paper_theory/runtime/engine/micro_initial.go) |
| Continuous node/edge energy | SMP `observables.MeasureEnergy` |
| Observation times, histograms, compact frames and initial-state identity | Theory adapter |
| Optional matched mesoscopic prediction | Public mesoscopic `kinetic.TraceFromState` |

The original matched experiment needed one complete initial opinion/graph state shared by multiple microscopic processes and its deterministic prediction. Its adapter retains that combined contract. A `micro_only` request skips the mesoscopic prediction while using the same SMP microscopic construction and updates. The new `population_micro` profile sends only such requests.

## Observation selection

The [population builder](../src/theory/runtime/population.py) declares the
two energies and the node and directed-edge distributions. Scalar
`inspection` switches select variance, discordant-edge fraction and
marginal reference energy independently. Population records carry
continuous microscopic energies and any selected continuous diagnostics.
Only an audit computes a second set of energies on a projected state.
The grid audit requests node mass alone for its endpoint comparison.

The matched relaxation protocol records the signed split budgets and
eligibility needed by its analysis. The outcome pilot requests extrema on
every opportunity and a terminal variance, without a parallel energy or
projection trace. Lifted initialization uses `initial_checkpoint` to write
the step-zero SMP checkpoint without running an update or collecting fields.
See the [observation contract](architecture.md#observation-contracts).

## Why the current batch command is not a direct substitute

SMP's native batch API already offers energy, binned distributions, checkpoint resume/branching and selected observation times. Two details require adaptation before it can reproduce this particular experiment:

- A fresh batch request constructs the model from scenario metadata. Its fresh request has no explicit opinion/graph payload. The theory design instead supplies a fixed-out-degree graph and separately sampled opinions through `InitFromState`, preserving the same initial state across algorithms, rules and process repetitions. Ordinary metadata initialization samples an ER graph; see the SMP [model constructor](../../social-media-models/simulation/model-builder.go).
- In the native batch experiment loop, `StopOnHalt` returns when stability is reached between requested observations. That return precedes the next endpoint measurement. Theory records the actual terminal distribution and continuous opinions even when the terminal step is outside the recording grid, and uses different cadences for scalar histories and large fields. See the native [batch contract](../../social-media-models/batch/protocol.go) and [experiment loop](../../social-media-models/batch/experiment.go).

The native research observer targets HK pathway/exposure measurements. Its current HK restriction and output contract do not cover this HK-and-Deffuant population experiment. These are API and observation differences; model updates continue to run in SMP.

## Stopping and recoverable state

The pure-micro adapter now calls SMP's public `NaturalStopReached()` predicate. SMP counts consecutive rounds with no successful rewiring and maximum opinion change below 1e-7; its `StableSteps > 60` condition gives 61 rounds. The profile caps execution at 20,000 completed rounds and records the actual terminal step and stop reason. It records only observations reached before stopping.

New naturally stopped runs save an SMP terminal checkpoint containing the microscopic graph, opinions, random/recommender state and stability count, with a content hash in the result metadata. Old scalar histories and B161 histograms retain their original observation role; they do not supply this recoverable state. Extending a saved plan's horizon is a separate operation from resuming its existing unfinished tasks.

## Focused optimization priorities

For a pure-micro run, the standalone `smp-kinetic` executable is unused. Omitting its separate build when the plan has no measure tasks can reduce build work; it does not change trajectory execution. The shared theory adapter still imports mesoscopic request/frame/projection types, so removing the mesoscopic source dependency entirely requires a separate transport/build boundary.

Further consolidation can move observation callbacks into a general SMP runner and reuse SMP's binned-state observer. That change needs explicit-state initialization, terminal-observation and bin-boundary/normalization parity checks. SMP's current `ProgressCallback` is progress notification rather than an error-returning scientific observation interface. There is no measured trajectory-speed benefit from replacing the existing adapter with a different runner; recommendations about computation speed require profiling the actual N=4000 workload.
