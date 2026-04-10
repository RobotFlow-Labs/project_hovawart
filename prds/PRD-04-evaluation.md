# PRD-04: Evaluation

> Module: HOVAWART | Priority: P1  
> Depends on: PRD-03  
> Status: Planned

## Objective

Benchmark HOVAWART against the paper’s published metrics and record the gap between paper claims and our reproducible setup.

## Context (from paper)

**Paper reference:** Section IV.  
Published results include:

- 200 simulation trials
- 60 field tests
- 95% landing success
- zero false negatives for human detection
- 70.22 mIoU segmentation

## Acceptance Criteria

- [ ] Evaluation harness runs on staged public data
- [ ] Metrics report is generated in markdown
- [ ] Gaps vs paper are attributed to code, data, or hardware differences
- [ ] unresolved metrics are explicitly marked blocked

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|---|---|---|---:|
| `scripts/evaluate_public_data.py` | public-data evaluation harness | IV-A / IV-B | ~120 |
| `tests/test_pipeline.py` | end-to-end smoke test | — | ~25 |
| `EVAL_REPORT.md` | recorded paper comparison | IV | ~80 |

## References

- Paper: IV-A, IV-B, IV-C
- Depends on: PRD-03
- Feeds into: PRD-07
