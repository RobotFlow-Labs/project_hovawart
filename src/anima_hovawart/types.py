"""Shared types for the SafeLand scaffold."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel


PAPER_CLASS_ORDER = [
    "Road",
    "Dirt",
    "Gravel",
    "Rock",
    "Grass",
    "Vegetation",
    "Tree",
    "Obstacle",
    "Animal",
    "Person",
    "Bicycle",
    "Vehicle",
    "Water",
    "Boat",
    "Wall",
    "Roof",
    "Sky",
    "Drone",
    "Train-Track",
    "Background",
]


class GridSpec(BaseModel):
    height: int
    width: int
    resolution_m_per_cell: float


class LandingCandidate(BaseModel):
    class_name: str
    center_x: int
    center_y: int
    clearance_m: float
    score: float


class BehaviorState(str, Enum):
    SEARCH = "search"
    MOVE_ABOVE_CANDIDATE = "move_above_candidate"
    DESCEND = "descend"
    HOLD = "hold"
    COMMIT = "commit"


class BehaviorDecision(BaseModel):
    state: BehaviorState
    action: str
    reason: str
