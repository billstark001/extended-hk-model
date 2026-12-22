"""Shared input checks and publication for analyses of saved activity prefixes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from common.io.atomic import atomic_path
from common.io.json import atomic_json, sha
from common.io.paths import reject_output_overlap
from common.io.references import portable_path, resolve_path, source_hashes
from common.settings import REPOSITORY_ROOT
from ehk.analysis import activity, activity_platforms

CONFIG = ["slice", "alpha", "q", "p"]


def read_runs(rows):
    """Read authenticated caches into [R,V] matrices using recorded node counts."""
    data = []
    for row in rows.to_dict("records"):
        path = Path(row["cache_path"])
        if sha(path) != row["cache_sha256"]:
            raise ValueError(f"cache hash changed: {path}")
        completed, v, meta = activity.load_run(path)
        for key in activity.IDENTITY + ["observed_len"]:
            if meta[key] != row[key]:
                raise ValueError(f"cache identity mismatch for {key}")
        for field in ("history", "replicate"):
            if field in meta:
                if field in row and row[field] != meta[field]:
                    raise ValueError(f"cache identity mismatch for {field}")
                row[field] = meta[field]
        row["nodes"] = int(meta["nodes"])
        if sha(path) != row["cache_sha256"]:
            raise ValueError(f"cache changed during read: {path}")
        data.append((row, np.column_stack((completed.astype(float) / row["nodes"], v))))
    return data


class AnalysisFiles:
    """Authenticate a collection and publish its derived products with a receipt."""

    def __init__(self, collection, output, *, sources, overwrite=False):
        root = resolve_path(collection, base=Path.cwd())
        self.output = Path(output).resolve()
        self.manifest_path = root / "manifest.csv"
        self.collection_path = root / "collection_complete.json"
        self.manifest_sha = sha(self.manifest_path)
        self.collection_sha = sha(self.collection_path)
        self.manifest = activity.read_manifest(root)
        if self.manifest[activity.IDENTITY].isna().any().any():
            raise ValueError("missing activity run identity")
        reject_output_overlap(
            self.output, [self.manifest_path, self.collection_path, root / "selection.csv", *self.manifest.cache_path]
        )
        if self.output.exists() and any(self.output.iterdir()) and not overwrite:
            raise ValueError("output is nonempty; choose a new directory or explicitly pass --overwrite")
        self.sources = [
            *sources,
            __file__,
            activity_platforms.__file__,
            activity.__file__,
            REPOSITORY_ROOT / "src/common/plateau.py",
            REPOSITORY_ROOT / "src/common/statistics.py",
        ]
        self.source_sha = source_hashes(self.sources, root=REPOSITORY_ROOT)

    def publish(self, outputs, receipt_name, details):
        # Verify the same inputs and code still underlie every cell before writing.
        if sha(self.manifest_path) != self.manifest_sha or sha(self.collection_path) != self.collection_sha:
            raise ValueError("collection identity changed during analysis")
        for row in self.manifest.itertuples(index=False):
            if sha(row.cache_path) != row.cache_sha256:
                raise ValueError("activity cache changed during analysis")
        if source_hashes(self.sources, root=REPOSITORY_ROOT) != self.source_sha:
            raise ValueError("analysis source changed during execution")
        receipt = {
            "path_base": "manifest-directory",
            "source_manifest": portable_path(self.manifest_path, base=self.output),
            "manifest_sha256": self.manifest_sha,
            "source_collection": portable_path(self.collection_path, base=self.output),
            "collection_complete_sha256": self.collection_sha,
            "source_sha256": self.source_sha,
            "runs": len(self.manifest),
            "parameter_p_cells": self.manifest.groupby(CONFIG).ngroups,
            "partial": False,
            **details,
        }
        self.output.mkdir(parents=True, exist_ok=True)
        for name, rows in outputs.items():
            if name.endswith(".json"):
                atomic_json(self.output / name, rows)
            else:
                with atomic_path(self.output / name) as temporary:
                    pd.DataFrame(rows).to_csv(temporary, index=False)
        receipt["output_sha256"] = {name: sha(self.output / name) for name in outputs}
        atomic_json(self.output / receipt_name, receipt)
        return receipt
