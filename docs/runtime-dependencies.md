# Runtime installation and data locations

The three repositories have separate responsibilities. Keep them as separate checkouts; `extended-hk-model` owns experiment orchestration, not the solvers.

| Repository                                                                                       | Owns                                                                                                                | Dependencies for this paper                                                                            |
| ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| [extended-hk-model](https://github.com/billstark001/extended-hk-model)                           | Python theory, experiment designs, fitting, analysis, figures, one small Go experiment adapter                      | Python packages in `pyproject.toml`; both runtime source checkouts for compiled micro/pair experiments |
| [social-media-models](https://github.com/billstark001/social-media-models)                       | Public microscopic Go dynamics/recommenders; `smp`, `smp-batch`, `smp-probe`; `smp_bindings` Python reader/launcher | Its own Go and Python dependencies; it does not import this experiment repository                      |
| [social-media-mesoscopic-models](https://github.com/billstark001/social-media-mesoscopic-models) | Public pair-measure Go dynamics; `bin/smp-kinetic`; `smp_meso_bindings` Python launcher                             | Its own Go and Python dependencies; it does not import this experiment repository                      |

## Install

Use Python >=3.11, NumPy >=2.0 and a Go version satisfying both runtimes' `go.mod` and the experiment engine (currently Go >=1.26.7). The micro command uses CGO/SQLite; install a C compiler for those CLI builds. The default mesoscopic backend is pure Go; Accelerate/OpenBLAS are optional and are not required here.

Create the project virtual environment without `--system-site-packages`, so an older Anaconda or user-site scientific stack cannot silently supply its dependencies. NumPy 2 is required by the analysis APIs, including `numpy.trapezoid`; upgrade the installed environment when updating the declared dependencies. Scientific protocols record the actual package versions: an environment upgrade creates a new analysis identity and does not rewrite or exempt frozen historical protocols.

Go 1.27 is the validated build series. Its `encoding/json` uses the new backend by default while retaining the existing v1 API and semantics; the [Go 1.27 release notes](https://go.dev/doc/go1.27#encodingjson) describe this change. The `go` versions in individual modules are compatibility minima, not a request to downgrade an installed compiler. Keep the recorded producer binary when resuming frozen runs; rebuild with the current toolchain for new runs.

For sibling checkouts, run these commands from the model repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,typecheck]' -e ../social-media-models -e ../social-media-mesoscopic-models
cp .env.example .env

go -C ../social-media-models build -o smp ./cmd/smp
go -C ../social-media-models build -o smp-batch ./cmd/smp-batch
go -C ../social-media-models build -o smp-probe ./cmd/smp-probe
go -C ../social-media-mesoscopic-models build -o bin/smp-kinetic ./cmd/smp-kinetic
python -m pytest -q
```

Only install the dependencies needed by the intended workflow. Reading energy NPZ/CSV inputs and redrawing figures require NumPy/SciPy/Matplotlib and this project, but do not require the Go binaries or either binding. Microscopic legacy record readers require `smp_bindings`. New measure scans require `smp_meso_bindings` and `smp-kinetic`. The shared validation/matched-population engine links both Go modules directly with generated `replace` entries, rather than launching the microscopic CLI.

For checkouts in other locations, edit the ignored `.env`:

```dotenv
SMP_BINARY_PATH=/path/to/social-media-models/smp
SMP_PROBE_BINARY=/path/to/social-media-models/smp-probe
EHK_PAPER_THEORY_OUTPUT_DIR=/path/to/generated/theory
```

The main `run` command builds both the public mesoscopic executable and the small experiment adapter; `resume` restores the original verified executable copies. The active CLI supports named research topics; `main`/`main_smoke` select all formal/smoke topics.

```sh
python -m experiments.paper_theory plan --profile main --work-dir /path/to/new-run
python -m experiments.paper_theory run --profile main --work-dir /path/to/new-run --publish-dir /path/to/export
python -m experiments.paper_theory plot --run-dir /path/to/export --tables-only
```

Keep `.venv`, control logs/caches and pending result commits on local APFS. Bulk records may remain external. `--control-dir`, `--micro-root`, `--meso-root` and `--backend` configure generation. Builds retain immutable source/module and binary hashes; changed build inputs require a new run. See the [workflow guide](../experiments/paper_theory/README.md).

## External data and output links

Large microscopic records and TB-scale workspaces remain external. Configure `SIMULATION_WS_PATH` to an ignored local workspace manifest and `SIMULATION_STAT_DIR`/`EHK_PAPER_OUTPUT_DIR` for the derived microscopic tables. The workspace JSON maps run groups to the actual mounted data directories. `SIMULATION_INSTANCE_NAME` must name a group present in that JSON. Missing volumes are a data-availability issue, not a reason to place the records in Git.

Theory offline commands take an explicit frozen dataset directory using `--run-dir`; it contains `plan.json`, bindings, `measure/raw`, and/or `micro/raw` plus shared `micro/pairs`. Portable plotting needs the frozen plan, `data_manifest.json`, `data/`, `analysis_manifest.json`, report and tables. Create these locally with `analyze --run-dir /external/dataset --output-dir /local/analysis`. Plotting and CSV reanalysis then work without either runtime binary or the raw volume. Historical audit libraries take explicit dataset roots. Energy-slot fitting/plotting takes an explicit baseline/expanded NPZ archive or shard directory through `--run-dir`, with `--dynamics`, `--epsilon`, `--alpha` and `--ratio`. The old scan/fit input settings and symlink layouts are retired; these offline commands do not need runtime executables.

Generated outputs, local environment/workspace manifests, links, builds and raw records remain ignored. Only code, fixed study definitions and documentation are versioned.

Publication is separate from Git. An optional data archive should include the selected files, recorded protocols, checksums, directory mapping and retrieval instructions. A DOI/archive service is not required to execute these workflows. No upload, download of bulk data, or archival publication is automatic.

The CAS 2026 study serves as a literature citation and motivates the question. It is not an input dataset or a rerun target of the theory workflow. Existing `experiments/paper` remains available for the original microscopic paper.

Both paper studies share `common.experiments` for plans, provenance, execution, progress and recovery. Original EHK simulations use its single concurrent task runner. Theory `run`/`resume` can use `--binding-batch` for mesoscopic measure batching. Tasks own the model APIs; the common package does not import either binding. Native batch launchers run in isolated process groups for interruption cleanup.

## EHK scientific workflows

Current EHK generation, measurement and plotting commands are listed in the [reproduction guide](paper-reproduction.md) and [experiment catalog](../experiments/paper/README.md). Use the [entry migration table](paper-entrypoint-migration.md) for moved modules. Supply actual mounted raw roots explicitly; archived drive letters and frozen source-map keys remain provenance, not current path defaults.
