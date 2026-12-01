# Bounded validation on saved data

This is retained historical evidence. Current ownership and executable commands are in [README](README.md); existing published tables can be plotted offline. Recorded source paths, hashes and smoke output names below remain original producer identities. They do not authorize collector resume after this source relocation or corrected dynamics from an old checkpoint.

2026-11-29. No new simulation was generated. During the initial implementation
validation, full acquisition of the 576-slot study was not launched; its
final-configuration smoke measured one record. Later user-run collection and
recovery are recorded separately below.

The `smoke` design authenticated and measured all 24 selected data2 records:
six fixed points, both policies, p=0/.5, original repeat sim0. Source observations
were capped at step512; adaptive collection retained the prefix covering the
first union and first pair windows. The immutable native dataset is at
`outputs/bridge_dynamics/smoke-20261129-v3`, study ID
`094e0b3a3b86604c70f12bf5bdac55d227a71fdaa1c6a075d8653c8d3a009dac`.
Its `study.json`, discovery certificates, native metadata and completion files
bind the actual measured versions and inputs. This is not a new independent
sample of 576 simulations.

| Check | Result |
|---|---:|
| Native acquisition | 24 complete, 0 failed |
| Strong native payload and unchanged-source verification | 24 passed |
| Resume of completed smoke | 24 cached, 0 new native jobs |
| Original saved states across these sources | 32,470 |
| Final retained dense observations | 6,734 |
| Final scientific SQLite bytes | 14,835,712 |
| Initial acquisition wall interval from durable journal | 563.705 s |
| Per-task measured wall range | 1.121–284.672 s |
| p=0 O/P metric comparisons with finite support | 5,274 equal |
| p=0 O/P comparisons without common estimable support | 486 reported unavailable |
| Window stock-flow checks | 1,344 checked, 0 nonzero residuals |

The initial acquisition ran alongside metadata-only preparation, without OS
cache control or host isolation. These are observed timings, not a speedup
benchmark or a reliable extrapolation to all records. Retained observations do
not count the additional discovery passes. The legacy accumulated-state reader
can load whole files, and source SQL filtering can have fixed costs.

A read-only query-plan inspection of the long-tail source
`data2/s_grad_sim0_rw1_dc2_rt3_op0/events.db` found an events-header scan, body
primary-key lookup and temporary ordering for both prefix Post and Rewiring
queries. This used `mode=ro&immutable=1` and `query_only=1`; no event payloads
were read by the audit and source file stats/directory entries were unchanged.
The plan confirms a possible fixed cost, not its quantitative share of the
long tail. No source index or Go code was modified.

The final formal configuration was separately exercised on one authenticated
record in `E:/ResearchData/ehk/original/20261129/bridge-six-point-v2`, including
the explicit frozen-unavailable control. Its strong source/payload verification
passed. At that validation checkpoint the formal status was
**1 measured, 574 missing, 1 unavailable**;
the excluded slot is described in the README. This repeat of a smoke source
does not increase the number of independent source records.

Statistics and d–f figures are recomputed offline from the immutable native
collections. Their manifests and receipts bind the actual estimator/storage
versions; a new analysis directory is used for the row-table schema. The
earlier single-JSON-table prototype is not the formal export format. Main and
per-cell figures explicitly mark SMOKE, retain zero and NA, and distinguish
O/P/U. PNG/PDF/SVG exports and numerical/source checks are part of the local
validation, not new paper conclusions.

At this validation checkpoint, the schema-2 analysis was `analysis-stream-v2/`,
with ordinary SQLite rows and bounded CSV exports. Its database is 106,164,224 bytes, compared with
232,284,160 bytes for the retired single-document prototype. It contains
46,080 run metrics, 1,344 window ledgers, 179,760 survival points, 103,680 box
summaries, 11,520 O/P contrasts and 46,080 coverage rows. Recalculation took
92.38 seconds on this host. `figures-stream-v2/` contains seven figures in
PNG/PDF/SVG (21 exports); rendering took 46.65 seconds. The actual combined
figure was inspected, and automated header/legend overlap checks passed.
`stream_equivalence_exact.json` records a six-table, order-independent exact
round-trip comparison with the prototype: all scientific values match, without
rounding. Booleans and JSON numeric fields are canonicalized; the only ignored
field is the corrected collection-status metadata for unsupported U-side rows.

The focused tests cover finite-weight KM ties/tails, censoring and unknown,
zero exposure, holder weighting, prefix discovery and recovery, output aliases,
source certification, unavailable evidence, storage streaming and portable
rendering. Windows symlink tests can be skipped when that capability is denied.
Use the README commands to run the checks and the remaining formal acquisition.

Focused verification at the replay revision: **56 tests passed, 2 Windows symlink tests skipped**;
mypy passed for all 17 new/changed bridge source modules and helpers. No full
formal acquisition, new simulation, source index mutation or Go edit was run.
The final resource audit also added constructor-failure connection cleanup and
its regression test after the schema-2 replay; its normal computation and
stored scientific values are unchanged.

## Configurable source selection follow-up

The source-selection entry point now accepts any batch with the same archive
and certified primary-record conventions; data2 remains the default. Temporary
real DocumentStore/snapshot tests cover data1, data3 and arbitrary batch labels,
an explicit flat run directory, a different SQLite file/origin/namespace,
identity mismatches, failed-source provenance and input/output protection.
The expanded suite passed **62 tests, with 2 Windows symlink skips**; all 17
bridge source modules/helpers passed mypy.

Only metadata preparation was repeated on the research volume. The new frozen
default study is `E:/ResearchData/ehk/original/20261129/bridge-six-point-v3`, ID
`cb03e0f6610e565f976076d6c3a4ed028b84e8b9a669917afd39f12d32528032`.
It freezes the resolved data2 run root, database, analysis ID, origin and
namespace, authenticating 575 of the same 576 fixed slots. The same one missing
primary reference remains explicitly failed preparation; no bridge collection
was started for v3. The v2 manifest and its initial measurement were preserved
during that source-selection follow-up.

## Shared progress and ETA follow-up

The saved 24 native collections were recomputed offline into
`analysis-progress-v1/` in **79.50 seconds**. The five analysis phases emitted
61 lines to stderr, including actual 10-second statistics heartbeats; stdout
contained one JSON receipt. All six CSV files are byte-identical to
`analysis-stream-v2/`, with no ignored fields. The receipt is
`analysis-progress-v1/progress_equivalence_exact.json`; stdout and stderr logs
are alongside that analysis directory. No native data were reacquired and no
source simulations were read or regenerated.

Deterministic fake-clock tests exercise recurring fast/slow patterns including
12 fast plus 36 slow tasks, regime changes, known cost groups, concurrent
completion order, active-tail support, cache/failure exclusions, batch queueing,
worker scheduling, heartbeat cleanup, output errors and journal replay. Shared
reporting is throttled, and snapshot predictions are cached by cost group or
phase so monitoring does not rescan timing history for every pending task.
Existing Windows source bindings retain their operational/scientific separation;
the frozen v3 bridge measurement-source identity is unchanged.

The final related checks cover **135 passing tests and 2 Windows symlink
skips**, including the pilot-freeze idempotency case rerun separately after
source files were quiescent. Mypy passed for 21 bridge, shared progress and
lifted operational source files. All runtime validation used temporary fake
records or existing native bridge collections; no full acquisition was run.

## User-run full collection and aggregation recovery

The user subsequently completed the v2 native collection: **575 complete,
1 unavailable primary reference, 0 unresolved**. The first full analysis completed
all 576 per-run grids in 20m19s, then failed in aggregate group 2611. Two RMST
values separated by two floating-point ULPs had type-7 quartiles that all rounded
to the unobserved midpoint; the zero-width fence contained no data. The fix
preserves the quartiles and uses the nearest bracketing observations only for
an empty fence. Normal fences and actual zero-IQR outliers are unchanged.

The running process was allowed to exit before source edits. Its unpublished
database and manifest were preserved. Using `--reuse-statistics`, recovery
validated the complete unique grids, frozen source/window snapshot, supported
producer and unchanged numeric dependencies, then copied a read-only snapshot.
No per-simulation estimator or native acquisition was called. Recovery completed
in **270.25 seconds**, with 575 measured records and the same one unavailable
slot. The recovered directory is
`E:/ResearchData/ehk/original/20261129/bridge-six-point-v2/analysis-recovered-20261129`.
Its receipt explicitly records the unpublished source and original SHA256
identities; the failed source database and manifest matched those hashes after
recovery. The superseded database was subsequently removed as recorded below.
It contains 1,105,920 run metrics, 31,976 window rows, 4,777,424 survival points,
252,288 box summaries, 276,480 O/P contrasts and 92,160 coverage rows.

ETA no longer requires every remaining group to have its own sample. After four
successful timings, unknown/evicted groups borrow labelled parent/global priors;
unsupported active tails use labelled age-based heuristics. True cold starts
and the domain-facing strict unknown API remain explicit. The actual recovered
15,363-unit aggregation reported numeric ETA with two prior-imputed index costs
after their original sample left the timing window. A deterministic 576-task
regression covers the late unavailable group at slot 413.

Final related checks: **164 model tests passed, 2 Windows symlink skips;
25 paper API tests passed; mypy passed for 19 source files**. Recovery fixtures
also compare all six CSV files byte-for-byte with normal analysis while
forbidding per-run re-estimation. Reader/row-table cleanup preserves the original
interruption without swallowing genuine SQLite errors.

Rendering the recovered full analysis completed in **407.58 seconds**, producing
seven figures in PNG/PDF/SVG (21 exports) in
`E:/ResearchData/ehk/original/20261129/bridge-six-point-v2/figures-recovered-20261129`.
The d/e/f and combined exports were inspected. The user accepted the current
plots pending a later unified layout adjustment; no further renderer change
was made in this follow-up.

## Superseded local cache cleanup

After recovery and rendering passed, the user requested removal of obsolete
large files. Cleanup removed **2,228 files, 9,077,170,060 bytes (8.454 GiB)**:

* 246 ignored, superseded paper-side `native.json` caches of at least 1 MiB;
  their `result.json` certificates, CSV exports, small JSON and figures remain.
* The failed full-analysis SQLite cache, whose raw tables are included in the
  complete recovered bundle. Its original manifest and recorded hashes remain.
* SQLite/CSV payloads from the prototype and two superseded smoke analyses;
  their compact receipts, equivalence proofs and smoke figures remain.
* Old temporary probe executables, unsuccessful or superseded metadata-only
  preparations, private build caches and a synthetic renderer fixture.

The exact local retirement inventory is
`outputs/bridge_dynamics/cleanup-20261129.json`; it records paths, sizes and
reasons. All targets were ignored/untracked, checked for path containment and
reparse points, and removed only after bridge processes had exited. Historical
receipts for retired payloads describe past validation, not files still present.

The raw `F:/pathway-index-scan` sources, all 575 complete native collections,
the fixed 24 native smoke collections, the v3 preparation, current discovery
certificates, the complete recovered analysis bundle and all 21 final figures
were retained. Post-cleanup authentication through `AnalysisTables` verified
the database, binding and all six CSV hashes and read a row from every table;
all 21 figure hashes still matched their receipt. No new acquisition,
per-simulation statistics or plotting was started for this cleanup.
