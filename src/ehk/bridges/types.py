"""Public contracts for bridge collections and censored episode summaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypeAlias, TypedDict

Channel: TypeAlias = Literal["U", "O", "P", "S"]
Scope: TypeAlias = Literal["union", "pair"]
Weighting: TypeAlias = Literal["holder", "episode"]
# SQLite decoding is a dynamic boundary. Scientific consumers validate these
# native records before constructing their narrower statistical contracts.
BridgeRow: TypeAlias = dict[str, Any]


@dataclass(frozen=True)
class EpisodeObservation:
    holder: int
    duration: int
    event: bool
    left_censored: bool
    reason: str
    entry: str


class SurvivalSummary(TypedDict):
    tau: float
    rmst: float | None
    status: str
    lower: float | None
    upper: float | None
    n_episodes: int
    n_holders: int
    n_events: int
    n_censored: int
    n_left_censored: int
    support: float
    weighting: str


class SurvivalCurveRow(TypedDict):
    time: float
    risk_weight: float
    event_weight: float
    censor_weight: float
    survival: float


class WindowAnalysis(TypedDict):
    window: BridgeRow
    survival: list[SurvivalSummary]
    curves: list[SurvivalCurveRow]
    residual_survival: list[SurvivalSummary]
    residual_curves: list[SurvivalCurveRow]
    entry_survival: dict[str, list[SurvivalSummary]]
    entry_curves: dict[str, list[SurvivalCurveRow]]
    episodes: BridgeRow
