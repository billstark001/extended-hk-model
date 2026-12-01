# Planned EHK experiment extensions

Status: the reposting/content extensions below remain **planned**. The simulator
audit now has an [implemented bounded campaign](../experiments/paper/validation/simulator_audit/README.md),
verified on 2026-12-01; its formal 192-trajectory scope remains unexecuted.
The other proposed coordinates below are not runnable profiles or completed
manuscript evidence. Existing studies are listed in the
[catalog](../experiments/paper/README.md).

The following proposed coordinates preserve the discussion's intended scope. They are planning inputs, not frozen executable plans. Common conditions are N=500, expected initial out-degree 15, epsilon=.45, history=0 and 10 recommendation slots.

| Extension | Proposed initial scope |
|---|---|
| Corrected natural reposting | (alpha,q)={(.03,.01),(.03,.03),(.03,.10),(.10,.03),(.10,.10),(.10,.30)}; 16 initial states per point; both M9 policies x p={0,.10,.25,.50}: 768 trajectories |
| Continuity and content controls | (alpha,q)={(.03,.10),(.05,.05),(.10,.03),(.10,.01)}; 16 initial states; OpinionM9 reference p=.10; active eligible checkpoint and late replication, preserving missing-stage coverage |
| Continuity schedule | 128-round window, 64 target placements per prescribed recipient; symmetric first/second-half continuous blocks and even/odd intermittent schedules; ordinary baseline; follow-up through 512 rounds; compare both policy backgrounds |
| Production | At the same checkpoint, retain/switch algorithm x target p={0,.10,.25}, for 512 rounds |
| Display | At fixed p=.10, ordinary feed; repost removal leaving gaps; equal-count random removal leaving gaps; original-post slot replacement; existing candidate-filter/backfill as a separately named policy |
| Old/corrected build audit | (alpha,q)={(.03,.01),(.03,.03),(.03,.10)} x p={0,.50} x two M9 policies x 8 initial states x two builds: 192 trajectories, plus bounded ID-permutation checks |

## Reposting: natural evolution and receiver-exposure continuity

Rerun the relevant natural trajectories with the corrected per-query ranked-tie rule from a common intended initialization. Both M9 policies, low/high p and representative active parameter states should connect endpoints, holder P-qualification lifetimes and actual compatible cross-group exposure. Historical six-point measurements remain descriptive evidence from their generating build.

The new continuity comparison has ordinary, continuous and intermittent branches at the same authenticated reference checkpoint. The manipulated object is the temporal sequence of compatible content actually received, not the holder identity. Match recipients, post multiset, delivery budget and intervention slots between the two scheduled arms. Randomize or symmetrize the continuous-block position so continuity does not always mean earlier delivery.

Freeze the schedule, treatment RNG, compatibility-failure rule and unavailable-content handling before the experiment. Preserve failed placements and diverging compatibility; do not retain only runs whose realized dose happened to match. Record every included compatible entry, its multiplicity, the total compatible denominator and its share in the HK mean. Equal post counts alone do not establish equal influence. Ordinary branches preserve the unmodified model.

The existing Go bridge intervention fills a missing compatible cross-camp opportunity and selects the first eligible candidate in deterministic order. The ranked-tie repair does not change that selector. Scheduled continuity therefore needs its own frozen placement plan or independent uniform intervention sampling. Its frozen-core/source definitions must also be distinguished from the existing sign-based cross-camp counters.

## Interventions: production, display and algorithm controls

Retain early/middle/late ordinary holding/switching as the baseline implemented comparison. Add independent production changes to p and display filtering under each prescribed algorithm condition at the same checkpoint. Increasing reposting remains one arm of a bidirectional test; the sign of its effect is an empirical outcome.

Specify whether display removal leaves a slot empty or replaces it. To attribute an effect to repost content, include a prespecified equal-count random-deletion or same-slot replacement control. Existing late bridge/filter arms inherit StructureM9 switching and cannot substitute for these crossed policy/content controls.

First target reference states with separation, remaining compatible candidates and ongoing adjustment. Use late low-activity states for replication. Keep the broader ordinary-switch design, while production, display and continuity extensions start at representative cells rather than a full factorial. Select cells/stages from the reference trajectory or pretreatment state; never stratify a causal comparison using post-treatment branch I_w.

## Runtime and network-scope validation

A small old/corrected-build comparison should preserve actual initialization identity and both binary/source bindings. Compare policy exposure and terminal behavior, plus degree and triad summaries, to decide whether the network-closure results need expanded reruns. No old Structure cache is a corrected-rule checkpoint.

The new interventions require auditable feed/mean-dose instrumentation and checkpoint pairing. Infrastructure tests and bounded transport checks verify execution, not the scientific effect. Parameter counts, final p values, schedules and formal replication size must be frozen in the owning protocol before launching these extensions.

The implemented `validation.simulator_audit` smoke uses these three cells,
one initial state per cell, both p values and policies, both builds, and 512
fixed rounds (24 trajectories). Native six-node ID-permutation tests cover
Opinion and cached/uncached Structure under three permutations each. Larger
degree/triad conclusions still require the declared formal replication scope.

The manuscript's final hypothesis paragraph remains unchanged, and historical hidden-repost means are not inserted into the main text by this migration.
