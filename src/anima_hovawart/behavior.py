"""Behavior-tree-style landing controller derived from SafeLand Section III-F.

The paper uses three sequences gated by altitude:

- **Landing Spot Available** — transitions from pure search into acquisition
  once a candidate exists and the UAV is under the search altitude.
- **Toward Landing Spot** — descends above the candidate while periodically
  revalidating the map until the commit altitude is reached.
- **Landing Commit** — final descent past 2 m, after which the landing is
  considered irreversible.

At any time, a dynamic obstacle inside the safety radius forces a HOLD: the
paper explicitly calls this out as non-optional because the zero-false-negative
human safety rule dominates descent progress.
"""

from __future__ import annotations

from .config import LandingConfig
from .types import BehaviorDecision, BehaviorState, LandingCandidate


class LandingBehaviorController:
    """Paper-derived landing policy with explicit altitude thresholds."""

    def __init__(self, config: LandingConfig) -> None:
        if config.commit_altitude_m >= config.min_radius_altitude_m:
            raise ValueError(
                "commit_altitude_m must be strictly below min_radius_altitude_m"
            )
        if config.min_radius_altitude_m >= config.search_altitude_m:
            raise ValueError(
                "min_radius_altitude_m must be strictly below search_altitude_m"
            )
        self.config = config

    def step(
        self,
        altitude_m: float,
        candidate: LandingCandidate | None,
        dynamic_obstacle: bool = False,
    ) -> BehaviorDecision:
        # Dynamic obstacles always dominate: the safety rule is non-negotiable.
        if dynamic_obstacle:
            return BehaviorDecision(
                state=BehaviorState.HOLD,
                action="pause_or_climb",
                reason="dynamic obstacle detected inside landing safety radius",
            )

        if candidate is None:
            return BehaviorDecision(
                state=BehaviorState.SEARCH,
                action="continue_search",
                reason="no safe landing candidate is currently available",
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
