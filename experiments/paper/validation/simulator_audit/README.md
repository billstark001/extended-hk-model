# Simulator-build and ID-permutation audit

This study compares the pre-tie-fix build with a corrected build from the same
actual initialized physical states and RNG. Default bounded scope is three
`(alpha,q)` points `(.03,.01),(.03,.03),(.03,.10)`, p=0/.5, both M9 algorithms,
history 0, one initialization per point, 500 nodes and a fixed 512-step horizon:
24 trajectories forming 12 old/corrected pairs. `--replicates 8 --horizon 20000`
declares the larger 192-trajectory matrix; that formal matrix has not been run.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m experiments.paper.validation.simulator_audit `
  --output E:/ResearchData/ehk/validation/20261201/simulator-audit `
  --old-binary E:/ResearchData/ehk/validation/20261201/runtime/smp-before-6173370.exe `
  --corrected-binary E:/ResearchData/ehk/validation/20261201/runtime/smp-864f6bb.exe `
  --old-source E:/ResearchData/ehk/validation/20261201/runtime/source-before-ties `
  --corrected-source D:/Research/social-media-models --workers 4
```

The old source is the detached `6173370cd249dd0b5be767fb7ad72e38b49617a4`
worktree, parent of `291c99c`; the corrected checkout is `864f6bb`. Both were
built with `go build -trimpath` into the output runtime directory. Build info,
binary SHA256, coordinates and complete requested metadata freeze in study.json.

Actual initial graph, opinions, retained posts, counters and all RNG streams
must match within each build pair. Recommender cache bytes are recorded by the
native snapshots and are not used as cross-build recovery inputs. The audit
keeps complete native histories and commits run summaries, per-node degree and
paired endpoint/network differences to analysis.sqlite. Triads use the canonical
directed-transitive-two-path calculation.

The experiment-owned native test constructs identical logical six-node cases
under three ID permutations. Opinion and cached/uncached Structure each make
16,000 two-item queries. Each ordered position must give all four tied eligible
roles 3,700--4,300 selections, without self/followee selection or replacement.
The same test runs against each source using an output-owned Go modfile; source
checkouts are unchanged. Corrected tests must pass. Old tests must execute all
nine cases and show the specific nonuniform-selection failure, which is retained
as the negative control. Full JSON counts and test logs are saved.

Verified on 2026-12-01: 24/24 trajectories, 12/12 physical/RNG pairs; corrected
ID-permutation cases passed and old bias was detected. A second invocation
reused all 24 native trajectories. Tests of native ranked-tie recovery, probe
isolation and old-cache rejection also passed; their JSON log is saved under
the output root. This bounded campaign establishes execution and the diagnostic
contrast, not formal population effect sizes.
