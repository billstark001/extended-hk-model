# Extended HK model

Microscopic code and reproduction workflows for [Segregation Before Polarization](https://arxiv.org/abs/2601.16457).

Install the Python project and the separate runtime bindings as described in [runtime installation and data locations](docs/runtime-dependencies.md). The microscopic solver stays in [social-media-models](https://github.com/billstark001/social-media-models); the pair-measure solver stays in [social-media-mesoscopic-models](https://github.com/billstark001/social-media-mesoscopic-models). Set executable, source and data paths through the ignored `.env` or environment.

The [portable-data guide](docs/portable-data.md) documents catalog-relative references, explicit legacy relocation, content fingerprints and checkpoint recovery without changing frozen scientific provenance.

This is a source-only reproduction repository. Scientific designs, seeded initialization, analysis and rendering belong here; generated observations, selection tables, caches and figures belong at explicitly selected external data/output locations. A manuscript checkout is not a runtime dependency. The [reproduction contract](docs/reproduction-contract.md) defines this role, permitted source content, historical-version identity and required generation routes for paper figures and tables. The [empty-data reproduction map](docs/fresh-reproduction.md) links every EHK and theory paper asset to its source generation and rendering route. Optional import and historical-rendering routes reuse existing observations; they do not replace the fresh simulation-to-figure route. In particular, the [history/reposting experiment](experiments/paper/reposting/history/README.md) documents a complete empty-directory workflow without pilot or paper data.

The [EHK experiment catalog](experiments/paper/README.md) groups work into main scan, mechanisms, reposting, interventions, sensitivity and validation. Read the [reproduction guide](docs/paper-reproduction.md) and [old-to-new entry-point table](docs/paper-entrypoint-migration.md) before launching or relocating data. Run `python -m experiments.paper.run --help` for canonical simulation profiles and `python -m experiments.paper.analyze --help` for saved-run measurement. `experiments.paper.protocols` registers purpose-owned designs. The [reanalysis guide](docs/ehk-reanalysis-20261122.md) retains historical result identities; archived drive letters do not identify the current mounted volume.

The main-paper Figure 1 uses two fixed, seeded examples to show network snapshots, realized activities and state-index paths. See the [Figure 1 reproduction guide](experiments/paper/mechanisms/pathway_formation/FIGURE1.md) for `figure1_design` simulation and `plot_baseline` rendering commands.

Both paper studies use `src/common/experiments` for task selection, frozen plans, recovery and timed progress; optional `--binding-batch` is implemented by their model adapters. Shared utilities live in `src/common`; microscopic model tools remain in `src/ehk`. The theory study uses `src/theory` for mathematical operators and observable definitions, and `experiments/paper_theory` for parameter designs, analysis and figures. See the [experiment guide](experiments/paper_theory/README.md) and [architecture](docs/architecture.md). The [historical data compatibility guide](experiments/paper_theory/MIGRATION.md) describes retained readers and retired theory workflows. Large data stays external; generated outputs remain ignored. CAS 2026 is a literature reference for the theory workflow and supplies no required raw dataset. Prior abandoned theory studies remain archival. Use `python -m experiments.paper_theory --help` for named research tasks and the main/main_smoke aggregates; it supports frozen-data analysis and CSV-only plotting, with shared pair predictions and resumable binary records.

Standalone workflow commands live in [`tools/`](tools/README.md): `hdd-bridge` archives completed SSD simulations to HDD, and `waitpid` attaches a follow-up command to an existing process.

The finite-population commitment study uses `src/lifted` and `experiments/paper_lifted`. Its separate `smoke`, `pilot` and `freeze` actions validate the runtimes and freeze a measured 6--8 hour design without starting formal simulations. See the [commitment workflow](experiments/paper_lifted/README.md).

## Development

Install the optional type checker and `ruff` to check the Python packages:

```sh
python -m pip install -e '.[typecheck]' ruff
ruff format src/common src/ehk src/theory experiments/paper_theory tests
ruff check src/common src/ehk src/theory experiments/paper_theory tests
python -m mypy
```

The root `ruff.toml` uses 120 columns and keeps short containers compact despite trailing commas. Public API docstrings describe units, array shapes, cache identity and output side effects; experiment protocols and generated numerical results retain their existing meaning.

`pyproject.toml` selects the typed theory/storage core, main workflow and positive contract fixtures for mypy. Tests also check that malformed seeds, missing task fields, misspelled energies and invalid pair hashes produce type errors when mypy is installed. Data contracts are concentrated in `common.types`, `theory.types` and `experiments.paper_theory.types`, following the [module boundaries](docs/architecture.md). They retain plain dictionaries, existing wire formats and NumPy arrays. `typing_extensions` supports the project's Python 3.11 minimum; no Pydantic dependency is needed.

Markdown prose uses one source line per natural paragraph, without fixed-width wrapping. Preserve the structural line breaks required by code blocks, tables and lists.

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{zhao2026segregation,
    title={Segregation Before Polarization: How Recommendation Strategies Shape Echo Chamber Pathways},
    author={Junning Zhao and Kazutoshi Sasahara and Yu Chen},
    year={2026},
    eprint={2601.16457},
    archivePrefix={arXiv},
    primaryClass={cs.SI},
    url={https://arxiv.org/abs/2601.16457},
}
```

## License

This project is licensed under the terms specified in the LICENSE file.

## Acknowledgments

This research investigates the critical role of algorithmic recommendations in fostering polarization on social media platforms. The findings provide theoretical frameworks for stage-dependent interventions, suggesting platforms could dynamically adjust algorithms to mitigate polarization without resorting to censorship.
