"""Export portable paper datasets using their owning study's analysis."""
import argparse
import json
from pathlib import Path
from ehk.analysis.bundle import export_bundle

from experiments.paper.study_registry import study_services


def export_dataset(dataset, output, *, require_complete=False):
    reader, analyzer = study_services(dataset)
    return export_bundle(dataset, output, read_study=reader, analyze_study=analyzer,
                         require_complete=require_complete)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Authenticate completed observations and calculate portable tables")
    export.add_argument("--dataset", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--require-complete", action="store_true")
    args = parser.parse_args(argv)
    manifest = export_dataset(args.dataset, args.output, require_complete=args.require_complete)
    print(json.dumps(manifest.__json__(), indent=2))


if __name__ == "__main__":
    main()
