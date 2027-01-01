# Moving moment measure runtime

`theory.parameters.Parameters(opinion_method="measure_moving")` selects the public mesoscopic moving representation. The default remains `measure`. `Parameters.to_dict()` preserves the original fixed-grid task parameter bytes; moving tasks explicitly include the representation version, two supports per physical bin, finite-count Gaussian HK closure, and histogram-L0 structure rule. Changing the method or closure requires a new run and cache identity.

The default representation is `moving_moment_v1`. Numerical mechanism controls can explicitly set `moving_representation_version` to `moving_moment_hull_v1`, `moving_linear_hull_v1`, or `moving_moment_source_v1`. Their parameters, requests, cache keys and pair overlay identities remain separate. All still use two supports per physical bin and the same physical DD/HK packet kernel.

The hull variant bounds new supports by the actual positive incoming hull. The linear variant preserves source-conditioned first moments but adds a nonnegative second moment, bounded in exact arithmetic by cell mass times the squared hull width divided by four. The source variant keeps the default frozen-input node supports and masses to rounding, while minimizing conditional first-moment error within each bin through a different source/edge coupling. It need not improve edge XY or nonlinear acceptance. These are independent controls, not established replacements or convergence certificates. Their initial compression, floating-point losses and source errors use the same explicit ledgers. The Go method documentation gives the full contracts.

The method retains aggregate bin moments M0/M1/M2 and transports nodes and edges with the same positive map. It does not preserve every source-conditioned moment or the full joint edge law. DD uses the retained atomic partner law; HK still uses the named Gaussian closure. Neither physical population `N` nor exposure counts are numerical support counts.

```python
from theory.parameters import Parameters
from theory.runtime.measure import measure_request

p = Parameters(opinion_method="measure_moving", bins=81, quadrature=33)
request = measure_request(
    "moving-example", p,
    observable_fields=("node_energy", "edge_energy"),
    snapshot_fields=("rho", "edge"),
    snapshot_taus=[0, 1, 4],
    final_snapshot_fields=("rho", "edge"),
)
```

All three output groups default to empty. A snapshot clock alone selects no arrays.
Energy scans declare both energies, comparison states and terminal states at
the adapter boundary. With a coarser recording cadence the archive gets the
first update directly from the requested snapshot energies on either grid.
Pair traces choose their own state clock and optional inspection scalars.
Matched relaxation requests the two energy curves, split budgets, eligibility
and the scheduled and terminal distributions. It does not request KDE,
homophily, velocity, potential, reference-energy or variance histories.

When requesting polarization, subjective distance, polarization first
passage or pathway, `distance_kde_subdivisions=8` selects the
[linear-binning estimator](mesoscopic-kde-equivalence.md).
With 512 output points over $[-0.08,2.08]$, this gives 4089 nodes with
distance spacing $2.16/4088 \approx 0.000528375734$.
Set it to zero to measure a direct Gaussian mixture. The setting alone
never enables an observable.

With no supplied initial state, moving requests use continuous uniform data, represented initially by two Gauss-Legendre points per physical bin. An explicit `initial_mass` specifies a B-cell law. An empirical atomic law instead supplies `initial_positions`, `initial_masses`, and optionally `initial_edge`; the edge matrix has row sums `degree * initial_masses`. Supplying an edge law preserves its joint information through the shared initial compression. Omitting it explicitly requests product initialization. The runtime records any initial compression ledger. Fixed-grid empirical projections must not be relabeled as the original continuous microscopic initial state.

Moving requests use `confidence_mode="actual_support"`. The physical per-update probabilities remain `influence * dt` and `rewiring_rate * dt`. Scaled time is `tau = alpha * physical_time`.

Measure snapshots keep B-cell `rho` and `edge` as read-only comparison projections, alongside `native_positions`, `native_masses`, and `native_edge`. Each snapshot carries its actual positions. Final native arrays use the `final_native_` prefix. The NPZ archive stores snapshot fields under `snapshot_`, retains actual-support energies at the first update, and preserves all native arrays without projecting them back into the dynamics.

Sampled `moving_ledgers` describe the last single opportunity step at each snapshot, rather than the whole interval since the previous snapshot. Their `moving_ledger_steps` identify those steps; step 0 has an empty ledger and any initial compression is recorded separately in diagnostics. NPZ stores the ledgers as `snapshot_moving_ledgers_json`, a Unicode JSON vector readable with `allow_pickle=False`. Portable bundles retain indexed JSON cells in CSV and `Bundle.case()` also exposes decoded `snapshot_moving_ledgers` dictionaries.

Pair traces use `positions` with native `rho` and `edge` in each frame; `projected_rho` and `projected_edge` are their B-cell observations. The top-level `axis` denotes the comparison grid only. `comparison_fields(frame, bins)` and `actual_fields(frame, bins)` in the study observation module distinguish these uses. Native representative tables contain atomic masses and positions; comparison tables explicitly identify their cell-mass representation.

Portable CSV bundles use schema 2, retain native array shapes and trace metadata, and can be analyzed after moving the bundle and disconnecting raw storage. The reader still accepts schema 1. Mixed-method task tables retain the union of parameter fields. Historical profile fingerprints remain unchanged.

Short studies selected through the composable experiment interface establish software and targeted numerical checks. They do not certify long-time branch convergence, finite-population correctness, or the Gaussian HK closure.
