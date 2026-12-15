# Extended HK model

Experiment designs, analysis tools and reproduction workflows for opinion–network coevolution under algorithmic recommendation. This repository accompanies two papers:

- [Segregation Before Polarization: How Recommendation Strategies Shape Echo Chamber Pathways](https://arxiv.org/abs/2601.16457) — microscopic experiments on recommendation, reposting and intervention pathways.
- [Mesoscopic Analysis for Opinion-Network Coevolution under Algorithmic Recommendation](https://arxiv.org/abs/2612.22474) — a deterministic node–edge measure model and matched microscopic comparisons.

The microscopic solver is maintained in [social-media-models](https://github.com/billstark001/social-media-models), and the mesoscopic solver in [social-media-mesoscopic-models](https://github.com/billstark001/social-media-mesoscopic-models). This repository provides the Python experiment workflows, mathematical definitions, observables, analysis and figures, together with experiment-specific runtime adapters.

## Installation

Use Python 3.11 or newer. From the repository root, create a virtual environment and install the Python project:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Simulation workflows also need the relevant runtime bindings, Go toolchain and compiled executables. Follow [runtime installation and data locations](docs/runtime-dependencies.md) for the complete setup and workflow-specific dependencies. Configure executable, source and data paths through environment variables or an ignored local `.env`, using [`.env.example`](.env.example) as a template. Offline plotting from exported analysis data does not require launching a solver.

## Reproduction workflows

Start with the [fresh reproduction map](docs/fresh-reproduction.md) for simulation-to-figure routes for both papers, including supplementary figures. Study-specific guides describe the parameter designs, execution, analysis and rendering:

| Study | Experiment guide | Model-specific Python tools |
| --- | --- | --- |
| Microscopic pathways | [EHK experiment catalog](experiments/paper/README.md) and [reproduction guide](docs/paper-reproduction.md) | [`src/ehk`](src/ehk) |
| Mesoscopic theory and microscopic comparisons | [Theory experiment guide](experiments/paper_theory/README.md) | [`src/theory`](src/theory) |
| Finite-population commitment study | [Commitment workflow](experiments/paper_lifted/README.md) | [`src/lifted`](src/lifted) |

Inspect the command interfaces before selecting an experiment:

```sh
python -m experiments.paper.run --help
python -m experiments.paper.analyze --help
python -m experiments.paper_theory --help
python -m experiments.paper_lifted --help
```

The theory guide distinguishes the historical manuscript design from current `main` and topic profiles, and documents portable SQLite analysis exports and plotting. Smoke profiles exercise the software workflow; use the formal designs for scientific runs. The microscopic paper's [Figure 1 guide](experiments/paper/mechanisms/pathway_formation/FIGURE1.md) and [history/reposting workflow](experiments/paper/reposting/history/README.md) provide detailed examples.

Keep generated scientific observations, analysis tables and figures in explicitly selected external data/output directories. The source repository contains fixed study designs, seeded initialization, analysis and rendering code; reproduction does not require a manuscript checkout. The [reproduction contract](docs/reproduction-contract.md) explains the distinction between fresh runs and historical observations. Use the [portable-data guide](docs/portable-data.md) when moving datasets, and the [entry-point migration table](docs/paper-entrypoint-migration.md) or [theory compatibility guide](experiments/paper_theory/MIGRATION.md) when working with older workflows.

Shared execution and analysis utilities live in [`src/common`](src/common); see the [architecture guide](docs/architecture.md) for module responsibilities. Standalone [workflow tools](tools/README.md) include `hdd-bridge` for archiving completed SSD simulations to HDD and `waitpid` for attaching a follow-up command to an existing process.

## Development

Install the test, type-checking and lint dependencies, then run the development checks from the repository root:

```sh
python -m pip install -e '.[test,typecheck]' ruff
python -m ruff format --check src experiments tests
python -m ruff check src experiments tests
python -m mypy
python -m pytest -q
```

Ruff uses the repository's [`ruff.toml`](ruff.toml); mypy checks the modules selected in [`pyproject.toml`](pyproject.toml). Runtime-dependent tests require the setup described in the [installation guide](docs/runtime-dependencies.md).

Markdown prose uses one source line per natural paragraph, without fixed-width wrapping. Preserve the structural line breaks required by code blocks, tables and lists.

## Citation

Please cite the paper relevant to the code or workflow you use.

For the microscopic study, [Segregation Before Polarization](https://arxiv.org/abs/2601.16457):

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

For the mesoscopic theory and matched comparisons, [Mesoscopic Analysis for Opinion-Network Coevolution under Algorithmic Recommendation](https://arxiv.org/abs/2612.22474):

```bibtex
@misc{zhao2026mesoscopic,
    title={Mesoscopic Analysis for Opinion-Network Coevolution under Algorithmic Recommendation},
    author={Junning Zhao and Kazutoshi Sasahara and Yu Chen},
    year={2026},
    eprint={2612.22474},
    archivePrefix={arXiv},
    primaryClass={physics.soc-ph},
    url={https://arxiv.org/abs/2612.22474},
}
```

## License

Released under the [MIT License](LICENSE).
