"""Export exact historical certificates from an external evidence root."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from common.io.atomic import atomic_path
from common.io.json import atomic_json, read_json, sha
from common.io.paths import reject_output_overlap
from common.io.references import portable_path, resolve_path

SOURCES = Path(__file__).with_name("certificate_sources.json")
MODEL = Path(__file__).resolve().parents[5]


def export(source_root, output, *, layout="bundle"):
    """Copy five certified input blobs to a separate external standalone bundle.

    ``bundle`` accepts an existing standalone certificate bundle; ``archive``
    accepts an archive root retaining the original artifact-relative paths.
    Neither layout requires an installed manuscript checkout or executable.
    """
    source_root = resolve_path(source_root, base=Path.cwd())
    output = Path(output).resolve()
    if layout not in ("bundle", "archive"):
        raise ValueError("unknown certificate source layout")
    reject_output_overlap(output, [source_root, MODEL])
    provenance = read_json(SOURCES)
    sources = []
    for record in provenance["files"]:
        source = source_root / record["path" if layout == "bundle" else "original_path"]
        if source.stat().st_size != record["bytes"] or sha(source) != record["sha256"]:
            raise ValueError("certificate source differs from preserved Git blob: " + str(source))
        destination = output / record["path"]
        if destination.exists() and (
            destination.stat().st_size != record["bytes"] or sha(destination) != record["sha256"]
        ):
            raise ValueError("refusing to replace a different existing certificate: " + str(destination))
        sources.append((source, destination, record))
    # Check the original scientific binding before publishing a new bundle.
    from .plots import certified_pathways

    inputs = {record["path"]: source for source, _, record in sources}
    uniform = inputs["uniform192/sample_plan.json"]
    uniform_rows, uniform_receipt = certified_pathways(
        read_json(uniform)["records"],
        plan_path=uniform,
        labels_path=inputs["uniform192/pathway_groups.csv"],
        label_receipt_path=inputs["uniform192/pathway_groups_receipt.json"],
    )
    matched = inputs["matched24/matched_sample_plan.json"]
    matched_rows, matched_receipt = certified_pathways(
        read_json(matched)["records"],
        matched_plan_path=matched,
        matched_identity_receipt_path=inputs["matched24/identity_receipt.json"],
    )
    for source, destination, record in sources:
        if not destination.exists():
            with atomic_path(destination) as temporary:
                shutil.copyfile(source, temporary)
                if sha(temporary) != record["sha256"]:
                    raise ValueError("certificate source changed while exporting: " + str(source))
    receipt = dict(
        provenance,
        export=dict(
            source_root=portable_path(source_root, base=output),
            path_base="manifest",
            source_layout=layout,
            source_provenance_sha256=sha(SOURCES),
            exporter_sha256=sha(__file__),
            uniform_selected=len(uniform_rows),
            uniform_groups=uniform_receipt["groups"],
            matched_selected=len(matched_rows),
            matched_adapter=matched_receipt["adapter"],
            simulation_payloads_read=False,
            new_measurements=False,
        ),
    )
    atomic_json(output / "sources.json", receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layout", choices=("bundle", "archive"), default="bundle")
    args = parser.parse_args(argv)
    receipt = export(args.source_root, args.output, layout=args.layout)
    print(f"Exported {len(receipt['files'])} byte-authenticated certificates to {args.output.resolve()}")


if __name__ == "__main__":
    main()
