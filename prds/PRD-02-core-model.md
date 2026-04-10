# PRD-02: Core Model

> Module: HOVAWART | Priority: P0  
> Depends on: PRD-01  
> Status: Initial scaffold complete

## Objective

Implement the SafeLand semantic-mapping core: segmentation interface, registration hook, Bayesian update, semantic decay, and safe landing candidate selection.

## Context (from paper)

**Paper reference:** Section III-B to III-E.  
SafeLand applies `SegFormer MiT-B3`, projects semantic probabilities to a metric ground map, updates the map with Bayesian filtering, and extracts safe landing spots using a distance transform.

Key paper constants:

- segmentation backbone: `SegFormer MiT-B3`
- semantic decay: `alpha = 0.1`
- safety radius: `rsafe = 3 m`
- person handling: conservative, zero-false-negative bias

## Acceptance Criteria

- [ ] Core code matches the published equation flow from Eq. 1 through Eq. 9
- [ ] Person-safe update path is implemented
- [ ] Landing candidate selection returns metric clearance
- [ ] `uv run pytest tests/test_mapping.py tests/test_landing.py -v` passes

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|---|---|---|---:|
| `src/anima_hovawart/segmentation.py` | segmentation adapters | III-B | ~80 |
| `src/anima_hovawart/mapping.py` | Bayesian map + registration | III-C / III-D | ~110 |
| `src/anima_hovawart/landing.py` | safe-spot selection | III-E | ~60 |
| `tests/test_mapping.py` | mapping test | Eq. 4-6 | ~30 |
| `tests/test_landing.py` | landing selector test | Eq. 8-9 | ~25 |

## References

- Paper: III-B, III-C, III-D, III-E
- Depends on: PRD-01
- Feeds into: PRD-03
