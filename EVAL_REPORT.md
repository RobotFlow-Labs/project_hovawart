# HOVAWART — SafeLand Evaluation Report

- Paper: SafeLand: Safe Autonomous Landing with Bayesian Semantic Mapping (2603.17430)
- Repo: https://github.com/markus-42/SafeLand
- Run frames: 16
- Candidate hit rate: 1.000
- Mean latency: 9.01 ms
- p95 latency: 16.83 ms
- Max person probability observed: 1.000
- Decision histogram: {'commit': 1, 'descend': 8, 'move_above_candidate': 7}

> **Status: BLOCKED** — SafeLand weights not available, harness ran on a deterministic synthetic frame set. Paper-aligned metrics (mIoU, landing success) cannot be reproduced until weights or a public training recipe are released.

| Benchmark | Metric | Paper | HOVAWART | Status | Notes |
|---|---|---:|---:|---|---|
| Semantic segmentation | mIoU | 70.22 | BLOCKED | blocked | weights unavailable |
| Landing success (field) | % | 95 | N/A | blocked | field tests require hardware |
| Human false negatives | count | 0 | 0 | pass | conservative mapper + selector forbid Person cells |
| Pipeline latency | ms / frame | ~80 (TRT FP16) | 9.01 | info | synthetic frame, fallback segmenter, no GPU |
