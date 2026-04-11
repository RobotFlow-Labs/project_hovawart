"""Tests for the SafeLand landing behavior controller."""

from __future__ import annotations

import pytest

from anima_hovawart.behavior import LandingBehaviorController
from anima_hovawart.config import LandingConfig
from anima_hovawart.types import BehaviorState, LandingCandidate


def _controller() -> LandingBehaviorController:
    return LandingBehaviorController(
        LandingConfig(
            search_altitude_m=15.0,
            min_radius_altitude_m=5.0,
            commit_altitude_m=2.0,
            safety_radius_m=3.0,
            pause_timeout_s=5.0,
        )
    )


def _candidate() -> LandingCandidate:
    return LandingCandidate(
        class_name="Grass",
        center_x=10,
        center_y=10,
        clearance_m=4.0,
        score=16.0,
    )


def test_dynamic_obstacle_always_holds():
    ctrl = _controller()
    decision = ctrl.step(altitude_m=1.0, candidate=_candidate(), dynamic_obstacle=True)
    assert decision.state == BehaviorState.HOLD.value


def test_no_candidate_stays_in_search():
    ctrl = _controller()
    decision = ctrl.step(altitude_m=10.0, candidate=None)
    assert decision.state == BehaviorState.SEARCH.value


def test_above_search_altitude_moves_over_candidate():
    ctrl = _controller()
    decision = ctrl.step(altitude_m=20.0, candidate=_candidate())
    assert decision.state == BehaviorState.MOVE_ABOVE_CANDIDATE.value


def test_between_search_and_commit_descends():
    ctrl = _controller()
    decision = ctrl.step(altitude_m=8.0, candidate=_candidate())
    assert decision.state == BehaviorState.DESCEND.value


def test_below_commit_altitude_commits():
    ctrl = _controller()
    decision = ctrl.step(altitude_m=1.5, candidate=_candidate())
    assert decision.state == BehaviorState.COMMIT.value


def test_invalid_altitude_ordering_rejected():
    with pytest.raises(ValueError):
        LandingBehaviorController(
            LandingConfig(
                search_altitude_m=5.0,
                min_radius_altitude_m=10.0,  # inverted
                commit_altitude_m=2.0,
                safety_radius_m=3.0,
                pause_timeout_s=5.0,
            )
        )
