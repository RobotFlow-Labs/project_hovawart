# HOVAWART: SafeLand — Master PRD
## ANIMA Wave-10 WARDOG Module #14

**Status:** Initial implementation pass complete  
**Version:** 0.2.0  
**Date:** 2026-04-10  
**Paper:** SafeLand: Safe Autonomous Landing with Bayesian Semantic Mapping  
**ArXiv:** https://arxiv.org/abs/2603.17430  
**Repo:** https://github.com/markus-42/SafeLand  
**Compute:** GPU-NEED  
**Defense Score:** 40/50  
**Tier:** T2

## 1. Executive Summary

HOVAWART implements the SafeLand landing pipeline as the Wave-10 safe-landing module for drone defense operations. The published method combines aerial semantic segmentation, metric projection onto a ground map, Bayesian semantic filtering with temporal decay, landing spot selection via distance transform, and a behavior-tree landing controller that explicitly prioritizes human safety.

For ANIMA, this module is adapted to:

- keep SafeLand’s core landing logic intact
- add a YOLO26-based human veto path where detector fusion is needed
- support both MLX and CUDA execution
- prepare for integration with the ANIMA ROS2/Gazebo stack and the 1.8M UAV training corpus

## 2. Verification Verdict

**Verdict:** `BUILDABLE BUT NOT FULLY REPRODUCIBLE`

What is verified:

- the paper is real and internally consistent
- the system architecture is clear enough to implement
- the main reported metrics are plausible for the described setup
- the reference GitHub repository exists

Red flags:

- the GitHub repository does not yet provide code or weights
- the paper does not fully publish the segmentation training recipe
- not all paper datasets are currently confirmed on the shared volume
- no independent reproductions are available yet

This is not a kill condition because the paper contributes a clear system pipeline that can be implemented from the text and adapted to ANIMA immediately.

## 3. What We Take

Directly from the paper:

- SegFormer MiT-B3 semantic segmentation backbone
- metric projection from image-space semantic probabilities to a discrete ground map
- Bayesian map update and semantic decay with `alpha = 0.1`
- person-safe update rule that treats human detections conservatively
- distance-transform landing spot detection with `rsafe = 3.0 m`
- three-step landing controller:
  - landing-spot-available sequence
  - toward-landing-spot sequence
  - landing-commit sequence
- key altitude thresholds:
  - search altitude: `15 m`
  - minimum-radius altitude: `5 m`
  - landing commit altitude: `2 m`

## 4. What We Skip

- author-specific deployment details not published in code
- exact TensorRT engine generation until official weights are available
- paper-specific field hardware replication beyond the published interface assumptions
- non-UAV-specific classes or workflows that do not support Shenzhen demo goals

## 5. What We Adapt

- `YOLO26` is the only allowed detector if a detector branch is used for person veto
- initial local testing uses a synthetic semantic segmenter until SafeLand weights exist
- ANIMA code paths must support `mlx`, `cuda`, and `cpu`
- data ingestion must pivot from the paper’s seven-dataset training bundle to:
  - internal 1.8M UAV corpus
  - VisDrone
  - UAVDT
  - optional DroneVehicle / SeaDronesSee expansion

## 6. System Architecture

```text
RGB frame
  -> semantic segmenter (paper: SegFormer MiT-B3)
  -> metric ground projection / registration
  -> Bayesian semantic mapper with temporal decay
  -> safe-class mask + distance transform
  -> landing candidate
  -> behavior-tree decision
  -> autopilot / ROS2 action

Optional ANIMA adaptation:
RGB frame
  -> YOLO26 person prior
  -> fuse as conservative person veto into semantic map
```

## 7. Published Metrics To Target

| Benchmark Area | Published Value | HOVAWART Target |
|---|---:|---:|
| Segmentation mIoU | 70.22 | 70.22 +/- 5 when training path is unblocked |
| Field landing success | 95% | >= 90% in simulator before field rollout |
| Human false negatives | 0 | 0 tolerated |
| Standalone segmentation throughput | 12 FPS TensorRT FP16 | match once weights exist |
| End-to-end Jetson speed | 1.3 / 2.0 / 3.2 Hz by power mode | instrument after deployment path exists |

## 8. Datasets

### Paper datasets

The paper states that the segmentation model is trained on **seven curated public aerial datasets** from refs `[33]` to `[39]`. Some are identifiable from the bibliography; some still need exact canonical IDs from code release.

| Dataset | Source Status | Notes |
|---|---|---|
| FloodNet | identified | listed in paper refs |
| Semantic Drone Dataset | identified | listed in paper refs |
| UAVid | identified | listed in paper refs |
| VDD | identified | listed in paper refs |
| Ref [33] dataset | unresolved | bibliography item does not uniquely expose dataset name |
| Ref [36] dataset | partially resolved | RGB/Thermal onboard drone dataset |
| Ref [38] dataset | partially resolved | aerial semantic-constraint dataset |

### ANIMA adaptation datasets

| Dataset | Status | Use |
|---|---|---|
| 1.8M Mega UAV | internal / pending inventory | primary ANIMA training source |
| VisDrone | staged on shared volume | initial public fine-tune / eval |
| UAVDT | not yet staged | tracking and UAV-domain transfer |
| DroneVehicle | optional | multimodal extension |
| SeaDronesSee | optional | maritime safety extension |

## 9. Execution Plan

### Phase 1 — Verified Foundation

- done: paper review
- done: reference repo verification
- done: root PRD rewrite
- done: initial code scaffold of mapper / selector / controller

### Phase 2 — Offline Reproduction

- build data registry for paper bundle
- implement real segmentation model wrapper
- run reference-style evaluation on available public data
- document metric deltas vs paper

### Phase 3 — ANIMA Adaptation

- fuse YOLO26 human prior if it improves safety recall
- add internal 1.8M UAV data path
- validate MLX/CUDA parity within tolerance

### Phase 4 — Deployment

- ROS2 node
- FastAPI serving path
- Docker image
- Gazebo and Shenzhen demo integration

## 10. Risks And Controls

| Risk | Impact | Control |
|---|---|---|
| No author code release | high | implement from paper, keep reference-free abstractions |
| Missing paper weights | high | use synthetic and public-backbone stubs until release |
| Incomplete dataset bundle | medium | start with `visdrone`, add paper bundle later |
| YOLO26 asset mismatch | medium | keep detector fusion optional, not core |
| Flat-ground assumption breaks on sloped terrain | high | document as known limitation and future extension |

## 11. Deliverables Created In This Pass

- real master PRD
- `ASSETS.md`
- full 7-part PRD suite under `prds/`
- task breakdown under `tasks/`
- initial SafeLand code scaffold under `src/anima_hovawart/`
- synthetic tests for config, mapping, landing selection
