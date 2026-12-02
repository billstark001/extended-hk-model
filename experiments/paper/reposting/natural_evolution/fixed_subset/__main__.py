"""Explicit-input CLI for historical fixed-subset bridge analyses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .controlled import render_controlled
from .episodes import analyze_episodes
from .plots import render_scan


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    for name in ("plot", "controlled", "episodes"):
        command = commands.add_parser(name)
        command.add_argument(
            "--scan",
            type=Path,
            required=True,
            help="scan_manifest.json and completed runs/<dataset>__<run_id> collections",
        )
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--channels", choices=("U", "O", "P", "S"), nargs="+", default=["U", "O", "P", "S"])
        command.add_argument("--csv", action="store_true", help="also export portable tables")
        cohort = command.add_mutually_exclusive_group(required=True)
        cohort.add_argument("--plan", type=Path, help="original frozen uniform-sample plan")
        cohort.add_argument("--matched-plan", type=Path, help="authenticated matched-subset plan")
        command.add_argument("--labels", type=Path, help="frozen pathway_groups.csv")
        command.add_argument("--label-receipt", type=Path, help="receipt binding the exact frozen plan and labels")
        command.add_argument("--matched-identity-receipt", type=Path, help="receipt binding the exact matched plan")
        if name == "plot":
            command.add_argument("--native-bins", type=int, default=25)
            command.add_argument("--normalized-bins", type=int, default=20)
            command.add_argument("--rate", choices=("both", "equal-run", "pooled"), default="both")
        elif name == "controlled":
            command.add_argument("--caps", type=int, nargs="+", default=[64, 256, 1024])
            command.add_argument(
                "--methods",
                nargs="+",
                choices=("epoch_relative_common", "absolute_overlap"),
                default=["epoch_relative_common", "absolute_overlap"],
            )
    return result


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.matched_plan:
        if args.matched_identity_receipt is None:
            cli.error("--matched-plan requires --matched-identity-receipt")
        if args.labels or args.label_receipt:
            cli.error("matched cohort cannot also use frozen --labels or --label-receipt")
    elif args.labels is None or args.label_receipt is None or args.matched_identity_receipt:
        cli.error("--plan requires --labels and --label-receipt, without a matched identity receipt")
    options = dict(
        channels=tuple(args.channels),
        export_csv=args.csv,
        plan_path=args.plan,
        labels_path=args.labels,
        label_receipt_path=args.label_receipt,
        matched_plan_path=args.matched_plan,
        matched_identity_receipt_path=args.matched_identity_receipt,
    )
    if args.command == "plot":
        receipt = render_scan(
            args.scan,
            args.output,
            native_bins=args.native_bins,
            normalized_bins=args.normalized_bins,
            rate=args.rate,
            **options,
        )
    elif args.command == "controlled":
        receipt = render_controlled(
            args.scan, args.output, caps=tuple(args.caps), methods=tuple(args.methods), **options
        )
    else:
        receipt = analyze_episodes(args.scan, args.output, **options)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return receipt


if __name__ == "__main__":
    main()
