"""Atomic SQLite document observations and completion indices for this study."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from common.io.json import fingerprint
from common.io.references import resolve_path
from common.runtime.failures import ProtocolError
from common.storage.documents import DocumentStore, DocumentWrite, DocumentWriter, encode_document

DATABASE = "study.sqlite"
META = "ehk-history-meta-v1"
RUNS = "ehk-history-runs-v1"
COMPLETE = "ehk-history-complete-v1"


def validate_record(task, record):
    """Validate measurements without assigning current-code provenance to old data."""
    summary = record["summary"]
    required = (
        "ip",
        "is_index",
        "ih",
        "iw",
        "rewiring_events",
        "normalized_rewiring_time",
        "subjective_index_auc",
        "closed_triads",
        "active_step",
        "stop_step",
    )
    for name in required:
        if not isinstance(summary.get(name), (int, float)) or not np.isfinite(summary[name]):
            raise ProtocolError(f"missing/nonfinite history measurement: {name}")
    for name in ("rewiring_events", "closed_triads", "stop_step"):
        value = summary[name]
        if isinstance(value, bool) or value < 0 or value != int(value):
            raise ProtocolError(f"invalid nonnegative integer count: {name}")
    if not 0 < summary["stop_step"] <= task["max_steps"]:
        raise ProtocolError("history stop step outside the frozen horizon")
    if summary.get("stop_reason") not in ("max_steps", "natural_stop"):
        raise ProtocolError("invalid history stopping reason")
    if summary["stop_reason"] == "max_steps" and summary["stop_step"] != task["max_steps"]:
        raise ProtocolError("incomplete capped trajectory")
    for name in ("initial_physical_sha256", "initial_rng_sha256"):
        if not isinstance(summary.get(name), str) or len(summary[name]) != 64:
            raise ProtocolError(f"missing actual initial-state certificate: {name}")
    indices, degrees = np.asarray(record["indices"]), np.asarray(record["degrees"])
    if (
        indices.ndim != 2
        or indices.shape[1] != 4
        or len(indices) < 2
        or not np.isfinite(indices).all()
        or indices[0, 0] != 0
        or indices[-1, 0] != summary["stop_step"]
        or not (np.diff(indices[:, 0]) > 0).all()
    ):
        raise ProtocolError("invalid adaptive index series")
    if (
        degrees.ndim != 2
        or degrees.shape[1] != 3
        or not np.isfinite(degrees).all()
        or not np.array_equal(degrees, np.floor(degrees))
        or not np.array_equal(degrees[:, 0], np.arange(len(degrees)))
        or (degrees[:, 1:] < 0).any()
    ):
        raise ProtocolError("invalid terminal degree observations")
    if record.get("raw", {}).get("format") != "smp-history-jsonl-gzip-v1":
        raise ProtocolError("unknown history raw format; this is not an SMP checkpoint")
    if not record.get("provenance"):
        raise ProtocolError("missing producer provenance")


class HistoryStore:
    """One SQLite owner; run and completion documents commit in one transaction."""

    def __init__(self, directory, readonly=False):
        self.directory = resolve_path(directory, base=Path.cwd())
        self.path = self.directory / DATABASE
        self.documents = DocumentStore(self.path, readonly=True) if readonly else DocumentWriter(self.path)
        self._plan_fingerprint = None
        self._tasks = {}

    def bind(self, plan):
        expected = plan.get("plan_fingerprint")
        content = {k: v for k, v in plan.items() if k != "plan_fingerprint"}
        if expected is None or fingerprint(content) != expected:
            raise ProtocolError("HistoryStore requires a frozen plan")
        saved = self.documents.get(META, "plan")
        if saved is not None and saved != plan:
            raise ProtocolError("history database belongs to a different frozen plan")
        if saved is None:
            self.documents.put(META, "plan", plan)
        self._plan_fingerprint = expected
        self._tasks = {task["id"]: fingerprint(task) for task in plan["tasks"]}

    def _key(self, task, plan):
        if self._plan_fingerprint is None:
            self.bind(plan)
        content = {k: v for k, v in plan.items() if k != "plan_fingerprint"}
        if plan.get("plan_fingerprint") != self._plan_fingerprint or fingerprint(content) != self._plan_fingerprint:
            raise ProtocolError("history operation differs from the bound frozen plan")
        if self._tasks.get(task["id"]) != fingerprint(task):
            raise ProtocolError("history task differs from its declared coordinates")
        return fingerprint([plan["plan_fingerprint"], task["id"]])

    def get(self, task, plan):
        key = self._key(task, plan)
        index = self.documents.get(COMPLETE, key)
        if index is None:
            return None
        document = self.documents.get(RUNS, key)
        if document is None:
            raise ProtocolError("completion index refers to a missing run document")
        if (
            document["plan_fingerprint"] != plan["plan_fingerprint"]
            or document["task_fingerprint"] != fingerprint(task)
            or document["task_id"] != task["id"]
        ):
            raise ProtocolError("stored history task identity changed")
        digest = fingerprint(encode_document(document["record"]))
        if digest != document["record_fingerprint"] or digest != index["record_fingerprint"]:
            raise ProtocolError("stored history observation changed")
        validate_record(task, document["record"])
        return document["record"]

    def put(self, task, plan, record):
        key = self._key(task, plan)
        validate_record(task, record)
        digest = fingerprint(encode_document(record))
        previous = self.get(task, plan)
        if previous is not None:
            if fingerprint(encode_document(previous)) != digest:
                raise ProtocolError("refusing to replace an authenticated history observation")
            return
        document = dict(
            schema=1,
            task_id=task["id"],
            task_fingerprint=fingerprint(task),
            plan_fingerprint=plan["plan_fingerprint"],
            record_fingerprint=digest,
            record=record,
        )
        self.documents.put_many(
            [
                DocumentWrite(RUNS, key, document),
                DocumentWrite(COMPLETE, key, dict(schema=1, task_id=task["id"], record_fingerprint=digest)),
            ]
        )

    def complete_ids(self, plan):
        return {task["id"] for task in plan["tasks"] if self.get(task, plan) is not None}

    def runs(self, plan):
        rows = []
        for task in plan["tasks"]:
            record = self.get(task, plan)
            if record is not None:
                rows.append(dict(task=task, record=record))
        return rows

    def close(self):
        self.documents.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
