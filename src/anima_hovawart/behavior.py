"""Minimal behavior-tree-style controller derived from the paper."""

from __future__ import annotations

from .config import LandingConfig
from .types import BehaviorDecision, BehaviorState, LandingCandidate


class LandingBehaviorController:
    """Paper-derived landing policy with explicit altitude thresholds."""

    def __init__(self, config: LandingConfig):
        self.config = config

    def step(
        self,
        altitude_m: float,
        candidate: LandingCandidate | None,
        dynamic_obstacle: bool = False,
    ) -> BehaviorDecision:
        if candidate is None:
            return BehaviorDecision(
                state=BehaviorState.SEARCH,
                action="continue_search",
                reason="no safe landing candidate is currently available",
            )

        if dynamic_obstacle:
            return BehaviorDecision(
                state=BehaviorState.HOLD,
                action="pause_or_climb",
                reason="dynamic obstacle detected inside landing safety radius",
            )

        if altitude_m > self.config.search_altitude_m:
            return BehaviorDecision(
                state=BehaviorState.MOVE_ABOVE_CANDIDATE,
                action="navigate_above_candidate",
                reason="candidate exists, but UAV is still above search altitude",
            )

        if altitude_m > self.config.commit_altitude_m:
            return BehaviorDecision(
                state=BehaviorState.DESCEND,
                action="descend_with_revalidation",
                reason="candidate remains valid and descent is still reversible",
            )

        return BehaviorDecision(
            state=BehaviorState.COMMIT,
            action="commit_landing",
            reason="landing commit altitude reached",
        )
