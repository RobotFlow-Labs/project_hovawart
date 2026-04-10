# PRD-03: Inference

> Module: HOVAWART | Priority: P0  
> Depends on: PRD-02  
> Status: Initial scaffold complete

## Objective

Create a runnable SafeLand pipeline that ingests a frame, updates the semantic map, proposes a landing spot, and emits a landing decision.

## Context (from paper)

**Paper reference:** Section III-A to III-F.  
The published system is a real-time perception and control loop, not just a segmentation model.

HOVAWART adaptation:

- keep SafeLand as the primary landing-policy stack
- optionally fuse YOLO26 person detections as a higher-confidence human veto

## Acceptance Criteria

- [ ] `python -m anima_hovawart` runs end to end
- [ ] pipeline returns a structured decision object
- [ ] behavior logic respects 15m / 5m / 2m altitude thresholds
- [ ] synthetic smoke path is deterministic

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|---|---|---|---:|
| `src/anima_hovawart/behavior.py` | landing controller | III-F | ~50 |
| `src/anima_hovawart/pipeline.py` | end-to-end orchestration | III-A to III-F | ~90 |
| `src/anima_hovawart/__main__.py` | CLI smoke entry | — | ~25 |

## References

- Paper: III-F
- Depends on: PRD-02
- Feeds into: PRD-04 / PRD-05
