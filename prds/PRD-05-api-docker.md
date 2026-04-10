# PRD-05: API And Docker

> Module: HOVAWART | Priority: P1  
> Depends on: PRD-03  
> Status: Planned

## Objective

Expose the pipeline as a service for ANIMA orchestration and package it for deterministic deployment.

## Context (from paper)

The paper releases SafeLand as a plug-and-play ROS package, implying a portable runtime boundary. HOVAWART adds a service boundary for stack composition.

## Acceptance Criteria

- [ ] FastAPI service exposes `/health`, `/ready`, and `/predict`
- [ ] Docker image runs the inference path with mounted config and assets
- [ ] Service fails clearly when weights are unavailable
- [ ] health checks do not require GPU execution

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|---|---|---|---:|
| `src/anima_hovawart/api.py` | REST serving layer | deployment adaptation | ~120 |
| `docker/Dockerfile.serve` | runtime image | deployment adaptation | ~40 |
| `docker-compose.serve.yml` | local service stack | deployment adaptation | ~35 |

## References

- Paper: abstract, V
- Depends on: PRD-03
- Feeds into: PRD-06 / PRD-07
