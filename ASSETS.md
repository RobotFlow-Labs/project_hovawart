# HOVAWART — Asset Manifest

## Paper
- Title: SafeLand: Safe Autonomous Landing with Bayesian Semantic Mapping
- ArXiv: 2603.17430
- Authors: Markus Gross, Andreas Greiner, Sai B. Matha, Felix Soest, Daniel Cremers, Henri Meeß

## Status
`ALMOST`

The paper is usable for implementation, but training reproducibility is blocked by missing public code and missing published weights.

## Pretrained Weights

| Model | Size | Source | Path on Server | Status |
|---|---|---|---|---|
| SegFormer MiT-B3 backbone | 47.3M params | paper cites SegFormer [40] | `/mnt/forge-data/models/segformer/mit_b3/` | MISSING |
| SafeLand segmentation weights | unknown | author repo / future release | `/mnt/forge-data/models/safeland/segformer_mit_b3_fp32.pth` | MISSING |
| SafeLand TensorRT FP16 engine | unknown | generated after weight release | `/mnt/forge-data/models/safeland/segformer_mit_b3_fp16.engine` | MISSING |
| YOLO26 human-veto model | project adaptation | ANIMA Wave-10 | `/mnt/forge-data/models/yolo26/yolo26m-uav.pt` | MISSING |

## Datasets

| Dataset | Size | Split | Source | Path | Status |
|---|---|---|---|---|---|
| FloodNet | unknown | train/val/test | paper ref [34] | `/mnt/forge-data/datasets/safeland/floodnet/` | MISSING |
| Semantic Drone Dataset | unknown | train/val/test | paper ref [35] | `/mnt/forge-data/datasets/safeland/semantic_drone/` | MISSING |
| UAVid | unknown | train/val/test | paper ref [37] | `/mnt/forge-data/datasets/safeland/uavid/` | MISSING |
| VDD | unknown | train/val/test | paper ref [39] | `/mnt/forge-data/datasets/safeland/vdd/` | MISSING |
| Paper ref [33] dataset | unknown | train/val/test | unresolved from paper text alone | `/mnt/forge-data/datasets/safeland/ref33/` | UNKNOWN |
| Paper ref [36] dataset | unknown | train/val/test | partially resolved from bibliography | `/mnt/forge-data/datasets/safeland/ref36/` | UNKNOWN |
| Paper ref [38] dataset | unknown | train/val/test | partially resolved from bibliography | `/mnt/forge-data/datasets/safeland/ref38/` | UNKNOWN |
| 1.8M Mega UAV | ~1.8M images | train/val/test | internal | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/mega_uav/` | MISSING |
| VisDrone | public | public | shared volume | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/wave10_staging/visdrone` | DONE |
| UAVDT | public | public | shared volume | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/uavdt/` | MISSING |

## Hyperparameters (from paper)

| Param | Value | Paper Section |
|---|---|---|
| segmentation_backbone | SegFormer MiT-B3 | III-B |
| segmentation_params | 47.3M | III-B |
| segmentation_metric | 70.22 mIoU | III-B / Table I |
| inference_optimization | TensorRT FP16 | III-B |
| bayes_decay_alpha | 0.1 | III-D |
| safety_radius_m | 3.0 | III-E |
| search_altitude_m | 15.0 | III-F |
| min_radius_altitude_m | 5.0 | III-F |
| commit_altitude_m | 2.0 | III-F |

## Expected Metrics

| Benchmark | Metric | Paper Value | Our Target |
|---|---|---:|---:|
| Semantic segmentation | mIoU | 70.22 | >= 66.7 |
| Field test | landing success | 95% | >= 90% |
| Human safety | false negatives | 0 | 0 |
| Response latency | intervention latency | sub-second | sub-second |

## Red Flags

- Author repo is not yet a runnable implementation.
- SafeLand segmentation weights are not yet public.
- Full dataset bundle is not fully identifiable from the paper text alone.
- Paper does not expose complete training hyperparameters.
