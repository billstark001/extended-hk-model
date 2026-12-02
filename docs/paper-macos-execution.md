# macOS execution handoff: 2026-12-01

This guide continues the Windows handoff from model `af1607a` on `codex/organize-paper-experiments`, paper `60234ef` on the same named branch, and Go runtime `bc2fc2d`. The handoff branches have not been merged into `main`. The macOS continuation prepares the runtime and checks command entry points; it does **not** launch the formal experiments below. Preserve local paper edits and historical raw data.

The checked Python entry points accept the handoff arguments. Fourteen modules passed `--help`; run and analysis plans both contain 1,600 / 300 / 200 / 200 tasks for the four small profiles. The staged and timing plans contain 496 and 432 initial-state groups; recommendation sensitivity contains 496 groups; process controls contain 48 groups with three arms. Help and plan checks establish dispatch and design expansion, not successful long trajectories, complete raw coverage, or scientific results. Formal analysis still requires the complete authenticated raw records.

## Setup and checks without a formal campaign

The shell blocks use syntax supported by macOS Bash 3.2 and zsh. Keep the variables in the same shell session. The setup creates pinned source worktrees and builds executables, but generates no experiment trajectories. Use the model handoff branch; fetching it does not merge it into `main`.

On this prepared Mac, the saved environment can be loaded directly before the checks or later execution commands. Sourcing the file only sets variables; it does not launch a task or rebuild the runtime.

```bash
source "$HOME/Desktop/programs/extended-hk-model/outputs/runtime/paper-20261201-v1/env.sh"
cd "$MODEL"
```

The complete setup below is for preparing or verifying the pinned sources and executables. Its Git configuration step adds the exact handoff branch fetch rule once, including in clones whose remote fetch rules were restricted to other branches.

```bash
set -euo pipefail

MODEL="$HOME/Desktop/programs/extended-hk-model"
GO_REPO="$HOME/Desktop/programs/social-media-models"
PY="$MODEL/.venv/bin/python"
S="/Volumes/Cache/ResearchData/ehk/supplement/20261201-v1"
A="/Volumes/Cache/ResearchData/ehk/audits/20261201-v1"
SRC="$A/sources"
LOCAL_RUNTIME="$MODEL/outputs/runtime/paper-20261201-v1"
SMP="$LOCAL_RUNTIME/smp"
PROBE="$LOCAL_RUNTIME/smp-probe"
VARIANTS="$S/recommender-variants"
CONCURRENCY=6
export MODEL GO_REPO PY S A SRC LOCAL_RUNTIME SMP PROBE VARIANTS CONCURRENCY

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 GOMAXPROCS=1 MPLBACKEND=Agg

"$PY" - <<'PY'
import os
from pathlib import Path
import subprocess

if not Path("/Volumes/Cache").is_mount():
    raise SystemExit("Mount /Volumes/Cache before preparing the data directories.")
repo = os.environ["MODEL"]
rule = "+refs/heads/codex/organize-paper-experiments:refs/remotes/origin/codex/organize-paper-experiments"
result = subprocess.run(["git", "-C", repo, "config", "--get-all", "remote.origin.fetch"],
                        text=True, capture_output=True)
if result.returncode not in (0, 1):
    result.check_returncode()
if rule not in result.stdout.splitlines():
    subprocess.run(["git", "-C", repo, "config", "--add", "remote.origin.fetch", rule], check=True)
PY
mkdir -p "$SRC" "$LOCAL_RUNTIME/tmp"
export GOTMPDIR="$LOCAL_RUNTIME/tmp" TMPDIR="$LOCAL_RUNTIME/tmp"

git -C "$MODEL" fetch origin \
    codex/organize-paper-experiments:refs/remotes/origin/codex/organize-paper-experiments
git -C "$MODEL" switch codex/organize-paper-experiments
git -C "$MODEL" pull --ff-only origin codex/organize-paper-experiments
git -C "$GO_REPO" fetch origin main repro/202603-58f8a49-deterministic

"$PY" - <<'PY'
import os
from pathlib import Path
import subprocess

repo = Path(os.environ["GO_REPO"]).resolve()
sources = Path(os.environ["SRC"]).resolve()

def git(*args):
    return subprocess.check_output(["git", *map(str, args)], text=True).strip()

for name, commit in (("current", "bc2fc2d"), ("march", "17e1f41"), ("pre-fix", "6173370")):
    expected = git("-C", repo, "rev-parse", commit + "^{commit}")
    target = sources / name
    if not target.exists():
        subprocess.run(["git", "-C", str(repo), "worktree", "add", "--detach", str(target), expected], check=True)
    actual_root = Path(git("-C", target, "rev-parse", "--show-toplevel")).resolve()
    if actual_root != target:
        raise SystemExit(f"Not the expected source worktree: {target}")
    actual = git("-C", target, "rev-parse", "HEAD")
    if actual != expected:
        raise SystemExit(f"Wrong commit in {target}: {actual}; expected {expected}")
    changes = git("-C", target, "status", "--porcelain", "--untracked-files=all")
    if changes:
        raise SystemExit(f"Source worktree is dirty; inspect without resetting it: {target}\n{changes}")
    print(f"Verified clean {name}: {actual}")
PY

"$PY" -m pip install -e "$MODEL" -e "$SRC/current"
go -C "$SRC/current" build -trimpath -o "$SMP" ./cmd/smp
go -C "$SRC/current" build -trimpath -buildvcs=false -o "$PROBE" ./cmd/smp-probe

export SMP_BINARY_PATH="$SMP"
export SMP_PROBE_BINARY="$PROBE"
export SMP_SOURCE_DIR="$SRC/current"
cd "$MODEL"
```

`LOCAL_RUNTIME` must reside on the Mac's local APFS volume. `/Volumes/Cache` holds data and source snapshots; local APFS holds the executable and Go/linker temporary files. The runtime build helpers also stage executable linking locally when an analysis destination is on the external volume. Do not move the executable output back onto that volume for execution. The explicit exports override old `.env` selections without editing that file. If the environment is already complete, `pip install --no-deps -e "$MODEL" -e "$SRC/current"` refreshes the editable bindings without resolving dependencies.

Worktree setup is idempotent: existing trees must have the pinned commit and no local changes. It never resets an unexpected tree. Reuse the frozen runtime for a campaign; source, binary, seed or numerical-protocol changes require a new dataset root. Do not rebuild over a runtime already bound to active work.

The following check only imports CLIs, asks for help and expands plans. It does not invoke simulation, analysis on raw records, or plotting on a dataset.

```bash
"$PY" - <<'PY'
import json
import subprocess
import sys

modules = (
    "experiments.paper.run",
    "experiments.paper.analyze",
    "experiments.paper.sensitivity.confidence_boundary.plot",
    "experiments.paper.mechanisms.network_structure.closure_comparison",
    "experiments.paper.mechanisms.pathway_formation",
    "experiments.paper.sensitivity.recommender_variants.study",
    "experiments.paper.sensitivity.recommender_variants.plot",
    "experiments.paper.interventions.staged_switching.plot",
    "experiments.paper.interventions.timing.plot",
    "tools.paper_records.bundle",
    "experiments.paper.validation.pathway_metrics.alignment",
    "experiments.paper.validation.pathway_metrics.alignment.run",
    "experiments.paper.validation.numerical_measurement",
    "experiments.paper.validation.simulator_audit",
)
for module in modules:
    subprocess.run([sys.executable, "-m", module, "--help"], check=True, stdout=subprocess.DEVNULL)
    print(f"CLI OK: {module}")

for profile, mode, count in (
    ("confidence_boundary", "epsilon", 1600),
    ("confidence_boundary_kh0_local", "epsilon", 300),
    ("closure_comparison", "replicate", 200),
    ("closure_comparison_kh0", "replicate", 200),
):
    run = json.loads(subprocess.check_output(
        [sys.executable, "-m", "experiments.paper.run", profile, "--plan-only"], text=True))
    analysis = json.loads(subprocess.check_output(
        [sys.executable, "-m", "experiments.paper.analyze", mode, "--design", profile,
         "--raw-root", "/nonexistent/plan-check-only", "--metadata-source", "record",
         "--opinion-peak-distance", "50", "--plan-only"], text=True))
    assert len(run["tasks"]) == analysis["planned"] == count, profile
    print(f"Plan OK: {profile}: {count}")

for module, arguments in (
    ("experiments.paper.run", ["recommendation", "--plan-only"]),
    ("experiments.paper.mechanisms.pathway_formation", ["plan"]),
    ("experiments.paper.sensitivity.recommender_variants.study", ["--plan-only"]),
    ("experiments.paper.validation.simulator_audit", ["--plan-only"]),
):
    subprocess.run([sys.executable, "-m", module, *arguments], check=True, stdout=subprocess.DEVNULL)
    print(f"Plan OK: {module} {' '.join(arguments)}")
PY
```

Stop after the checks when only preparation is authorized. Every block below is a separate formal execution step to run later.

## Formal supplementary experiments

The intended work is fixed-seed regeneration of the epsilon scan (1,600 trajectories), its history-0 local check (300), closure comparisons at history 3 and 0 (200 each), process controls (four cases × 12 initial states × full/q=0/alpha=0 = 144 trajectories, fixed 2,048 updates), and fresh staged reference trajectories/checkpoints (496 groups). The independent timing follow-up has 432 groups and four arms; only the existing staged evidence gate can release it.

Recommendation sensitivity has 496 groups and 7,056 trajectories, each capped at 20,000 updates or natural termination. The Windows campaign was already running at handoff (141 groups had completed when inspected); do not launch a second Windows copy. The macOS command is an alternative execution, not an additional independent repeat when seeds match. Allow disk space for each new batch separately.

```bash
for profile in confidence_boundary confidence_boundary_kh0_local \
               closure_comparison closure_comparison_kh0; do
    "$PY" -m experiments.paper.run "$profile" \
        --run-dir "$S/$profile/raw" --smp-binary "$SMP" --concurrency "$CONCURRENCY"

    case "$profile" in
        confidence*)
            mode=epsilon
            renderer=experiments.paper.sensitivity.confidence_boundary.plot ;;
        *)
            mode=replicate
            renderer=experiments.paper.mechanisms.network_structure.closure_comparison ;;
    esac
    database="$S/$profile/statistics/stats-v3.sqlite"
    "$PY" -m experiments.paper.analyze "$mode" --design "$profile" \
        --raw-root "$S/$profile/raw" --metadata-source record \
        --origin "${profile}-seeded" --database "$database" \
        --opinion-peak-distance 50 --concurrency "$CONCURRENCY"
    "$PY" -m "$renderer" --database "$database" \
        --origin "${profile}-seeded" --output "$S/$profile/figures"
done

"$PY" -m experiments.paper.mechanisms.pathway_formation run \
    --directory "$S/process-controls" --smp-binary "$SMP" --concurrency "$CONCURRENCY"
"$PY" -m experiments.paper.mechanisms.pathway_formation analyze \
    --directory "$S/process-controls" --concurrency "$CONCURRENCY"
"$PY" -m experiments.paper.mechanisms.pathway_formation plot \
    --directory "$S/process-controls"

"$PY" -c 'import sys; from pathlib import Path; from experiments.paper.interventions.staged_switching.study import run_campaign; run_campaign(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))' \
    "$S/interventions" "$SMP" "$CONCURRENCY"

"$PY" -m experiments.paper.sensitivity.recommender_variants.study \
    "$VARIANTS" --smp-binary "$SMP" --concurrency "$CONCURRENCY"
```

Peak distance 50 is the primary analysis. To inspect distance 20, analyze the same raw records with `--opinion-peak-distance 20` and a separate analysis destination; do not rerun simulation for that check. Keep the declared seed namespaces and actual initialization evidence. Matching nominal seeds alone do not certify cross-build physical or RNG pairing.

Corrected natural reposting (a draft scope of 768 trajectories), receiver continuity, and production/display controls still lack complete frozen execution protocols. There is no command for them here. Existing bridge and hide-reposts arms do not replace those experiments; see [the planned extensions](paper-planned-experiments.md).

## Formal three-version simulator audit

The full design has six `(alpha,q)` points × four repost probabilities × `St0/Op0/Op2/Op6` × eight initial states × three builds: **2,304 trajectories**, each capped at 20,000 updates or natural termination. The setup pins all three actual source trees. The March tree is a documented representative reconstruction, not an authenticated recovery of the original data3 producer. The old Windows directory named `social-media-models-march-repro` had the current version checked out and must not be treated as March merely because of its directory name.

```bash
audit_args=(
    --output "$A/simulator-three-builds"
    --march-source "$SRC/march"
    --pre-fix-source "$SRC/pre-fix"
    --current-source "$SRC/current"
    --replicates 8
    --max-steps 20000
    --concurrency "$CONCURRENCY"
)
"$PY" -m experiments.paper.validation.simulator_audit "${audit_args[@]}"
```

This command builds the adapters and produces the analysis database, version differences, and individual/grouped timing tables. Repeating the identical command authenticates and reuses completed trajectories before summarizing again. Concurrent timings are operational run measurements; they are not controlled speedup claims. See the [owning protocol](../experiments/paper/validation/simulator_audit/README.md) for initialization certificates, stopping, saved histories and interpretation.

The whole main scan is not yet designated for mandatory rerunning. First inspect the three-version effects on endpoints, `I_w`, degree distributions and triads. Completed historical P/E, threshold and Figure 5 read-only audits do not need new simulation because directories moved.

## Paired results and the current canonical metric baseline

Run this section only after the relevant simulations have finished. A timing dataset that was never released by the staged gate is skipped. A dataset that exists but is incomplete is rejected by `--require-complete`; a `plan.json` alone is not evidence of completion. The explicit empty-input check also avoids expanding an empty array under Bash 3.2 with `set -u`.

```bash
bundle_args=()
bundle_count=0
for name in variants staged timing; do
    case "$name" in
        variants)
            dataset="$VARIANTS"
            renderer=experiments.paper.sensitivity.recommender_variants.plot ;;
        staged)
            dataset="$S/interventions/staged"
            renderer=experiments.paper.interventions.staged_switching.plot ;;
        timing)
            dataset="$S/interventions/staged_timing"
            renderer=experiments.paper.interventions.timing.plot ;;
    esac
    [[ -f "$dataset/plan.json" ]] || continue
    "$PY" -m "$renderer" "$dataset"
    bundle="$A/bundles/$name"
    if [[ ! -f "$bundle/data/manifest.json" ]]; then
        "$PY" -m tools.paper_records.bundle export \
            --dataset "$dataset" --output "$bundle" --require-complete
    fi
    bundle_args+=(--bundle "$bundle")
    bundle_count=$((bundle_count + 1))
done

if [[ "$bundle_count" -eq 0 ]]; then
    printf '%s\n' 'No paired datasets found. Complete the relevant simulations before metric preparation.' >&2
    exit 1
fi

"$PY" -m experiments.paper.validation.pathway_metrics.alignment prepare \
    "${bundle_args[@]}" --output "$A/metric-preparation"
"$PY" -m experiments.paper.validation.pathway_metrics.alignment.run \
    --preparation "$A/metric-preparation" --output "$A/canonical-baseline" \
    --concurrency "$CONCURRENCY"
```

An old baseline currently fails with `unknown PipelineStatus fields: ['workers']`. Rebuild a new current analysis directory from its saved raw trajectories. Do not edit old JSON, receipts or metric identities to force reuse. Portable bundles retain their authenticated source identities; if data have moved from Windows, use the owning alignment command's explicit raw-root mapping and relocation checks rather than rewriting historical locations.

## KDE numerical audit after the baseline is complete

Rebuild the current canonical baseline over complete long trajectories first. Start with 32 initial-state task groups and compare exact KDE with `B=1021/2041/4081/8161`. Formal benchmark timing uses one concurrent task and must run after the other compute campaigns have ended.

```bash
"$PY" -m experiments.paper.validation.numerical_measurement \
    --preparation "$A/metric-preparation" --baseline "$A/canonical-baseline" \
    --output "$A/kde-32" --max-tasks 32 \
    --bins 1021 2041 4081 8161 --benchmark-states 64 --repeats 3 --concurrency 1
```

The command collects, summarizes errors and renders figures. If 32 groups omit important conditions or cannot assess interval stability, replace `--max-tasks 32` with `--full` and use the distinct output `$A/kde-full`; preserve `$A/kde-32`.

The prior short audit covered only three groups and 21 short paths. At `B=4081` its maximum `I_p` error was about `1.95e-6` and maximum `I_w` error about `1.95e-7`; this did not show clear numerical failure, but cannot establish long-run behavior, sampling-grid robustness or confidence-interval stability. The historical Windows report remains at `E:/ResearchData/ehk/validation/20261201/numerical-measurement/report/report.md`; the Mac does not assume that drive-letter path is mounted locally.
