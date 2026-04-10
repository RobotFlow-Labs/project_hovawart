# PRD-07: Production Hardening

> Module: HOVAWART | Priority: P2  
> Depends on: PRD-04, PRD-05, PRD-06  
> Status: Planned

## Objective

Harden HOVAWART for repeatable deployment, export, monitoring, and demo readiness.

## Context (from paper)

**Paper reference:** conclusion and deployment notes.  
The paper demonstrates a real onboard system on Jetson AGX Orin, so production engineering matters as much as model accuracy.

## Acceptance Criteria

- [ ] export plan exists for PyTorch -> TensorRT path
- [ ] missing-weight and missing-data failures are explicit
- [ ] monitoring emits latency, candidate confidence, and veto rates
- [ ] release checklist exists for Shenzhen demo

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|---|---|---|---:|
| `TRAINING_REPORT.md` | reproducibility and deployment record | V | ~120 |
| `scripts/export_trt.py` | export path | III-B / deployment | ~100 |
| `scripts/check_runtime.py` | startup checks | production | ~60 |

## References

- Paper: V
- Depends on: PRD-04, PRD-05, PRD-06
- Feeds into: Demo release
