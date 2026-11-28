"""Frozen identities and protocols for the bridge dynamics study."""
from __future__ import annotations
from typing import Any, TypedDict
from typing_extensions import NotRequired


class StudyTask(TypedDict):
    id: str
    run_id: str
    dataset: str
    source: str
    replicate: int
    alpha: float
    q: float
    p: float
    policy: str
    history: int
    parameter_cell: str
    region: str
    pathway: str
    source_fingerprint: str
    source_files: list[dict[str, Any]]
    metadata: dict[str, Any]
    terminal_step: int
    primary_reference: dict[str, Any]
    preparation_status: NotRequired[str]
    preparation_error: NotRequired[str]


class StudyManifest(TypedDict):
    schema: int
    study_id: str
    profile: str
    protocol: dict[str, Any]
    tasks: list[StudyTask]
    runtime: dict[str, Any]
    source_sha256: dict[str, str]
    manifest_sha256: str
