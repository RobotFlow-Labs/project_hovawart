# HOVAWART — Design & Implementation TODO

Paper: SafeLand: Safe Autonomous Landing with Bayesian Semantic Mapping (2026-04-10)
ArXiv: https://arxiv.org/abs/2603.17430
Defense Score: 40/50 | Tier: T2

## Paper Verification
- [x] Read paper fully
- [x] Clone reference repo (if exists): https://github.com/markus-42/SafeLand
- [ ] Run reference repo demo/tests
- [x] Identify gaps vs our hardware
- [x] Document: take / skip / adapt
- [x] Verdict: PARTIAL / BUILDABLE / NOT REPRODUCIBLE YET

## Architecture Design
- [x] Define input/output interfaces
- [x] Map dependencies to other wave modules
- [x] Choose backbone models
- [x] Design config schema (Pydantic)
- [x] Draw architecture diagram in PRDs

## Phase 1 — Scaffold
- [x] pyproject.toml with dependencies
- [x] src/anima_hovawart/ package structure
- [x] Config loading (TOML + Pydantic)
- [x] Synthetic test fixtures
- [x] Unit test skeleton
- [ ] Docker setup verification

## Phase 2 — Paper Reproduction
- [ ] Download reference dataset
- [x] Implement core method
- [x] Implement model architecture scaffold
- [ ] Train on reference dataset (GPU)
- [ ] Train on 1.8M mega UAV dataset
- [ ] Eval: match paper metrics (±5%)
- [ ] Document results in NEXT_STEPS.md

## Phase 3 — Hardware Adaptation
- [ ] Sensor data pipeline (ZED 2i / Unitree LiDAR)
- [ ] MLX port (Apple Silicon)
- [ ] CUDA optimization (Vast.ai GPU)
- [ ] Live inference test
- [ ] Performance benchmarks (FPS, latency, memory)

## Phase 4 — Integration
- [ ] ROS2 node (topic pub/sub)
- [ ] Simulator bridge (Gazebo)
- [ ] Docker container (extends wave10 base image)
- [ ] API endpoints for stack composition
- [ ] Integration tests
- [x] README.md finalized for initial stage
- [ ] Shenzhen demo ready
