# HOVAWART — Execution Ledger

Resume rule: Read this file COMPLETELY before writing any code.
This project covers exactly ONE paper: SafeLand: Safe Autonomous Landing with Bayesian Semantic Mapping.

> Last updated: 2026-04-11
> MVP Readiness: 70% (build complete, training blocked)

## 1. Working Rules
- Work only inside `project_hovawart/`
- This wave has 33 parallel projects, 33 papers, 33 agents
- Prefix every commit with `[HOVAWART]`
- Stage only `project_hovawart/` files
- Do NOT start dataset downloads until download gate is opened
- VERIFY THE PAPER BEFORE BUILDING ANYTHING
- Record every reproducibility red flag here before expanding scope

## 2. The Paper
- **Title**: SafeLand: Safe Autonomous Landing with Bayesian Semantic Mapping
- **Date**: 2026-04-10
- **ArXiv**: https://arxiv.org/abs/2603.17430
- **Repo**: https://github.com/markus-42/SafeLand
- **Compute**: GPU-NEED
- **Defense Score**: 40/50
- **Verification status**: PARTIAL (see §2a)

## 2a. Verification Findings
- Paper PDF read end-to-end on 2026-04-10.
- System pipeline: SegFormer MiT-B3 → metric projection → Bayesian filter
  (`alpha = 0.1`) → distance-transform landing (`rsafe = 3 m`) → three-stage
  behavior tree.
- GitHub repo exists (one preprint commit, README only, no code or weights).
- Paper omits a full training recipe.
- Shared dataset volume currently exposes `visdrone`; full seven-dataset
  bundle not yet staged.
- No independent reproductions yet — expected for a brand-new paper.
- Verdict: **BUILD READY, TRAINING BLOCKED**. Do NOT kill the project.

## 3. Status (2026-04-11)

### Done
- [x] Paper read end-to-end
- [x] Reference repo verified (empty)
- [x] Initial code scaffold (PRD-01 + seed of PRD-02/03)
- [x] **PRD-02** — Real SegFormer adapter, paper-faithful mapping, hardened landing selector
- [x] **PRD-03** — Pipeline hardening, YOLO26 human-prior fusion, CLI with `--backend`
- [x] **PRD-04** — Evaluation harness, training stub, e2e tests, EVAL_REPORT.md
- [x] **PRD-05** — FastAPI `/health` `/ready` `/predict`, Dockerfile.serve, docker-compose.serve.yml
- [x] **PRD-06** — ROS2 node + launch file + anima_module.yaml
- [x] **PRD-07** — TRAINING_REPORT.md, export_trt.py (staged), check_runtime.py
- [x] 25 tests passing (config, mapping, landing, segmentation, behavior, pipeline, api, ros2 helpers)
- [x] Module venv isolated (.venv with numpy, opencv-headless, pydantic, pytest)
- [x] Hero image generated via /anima-create-hero (hero.png)

### TODO (unblocked by this session)
- [ ] Wait for NIGHTHAWK DONE.flag or free GPU 0/1
- [ ] Clone SafeLand upstream when weights ship
- [ ] Replace `scripts/train.py` stub with real SegFormer finetune loop
- [ ] Re-run evaluation against staged data with real weights
- [ ] Export ONNX + TRT FP16 + TRT FP32 via `scripts/export_trt.py --stage all`
- [ ] Push to HF `ilessio-aiflowlab/project_hovawart`

### Blocking
- GPU contention: NIGHTHAWK owns GPUs 2-7 until mid next week
- SafeLand weights not public
- Full seven-dataset paper bundle not staged

### Downloads Needed (not yet triggered)
- SegFormer MiT-B3 pretrained backbone — ~200 MB — `hf download nvidia/mit-b3`
- SafeLand finetuned weights — unknown — upstream release pending
- FloodNet, Semantic Drone Dataset, UAVid, VDD — multiple GB each — paper refs [33]-[39]

## 4. Hardware
- **Mac Studio M-series**: MLX development
- **GPU Server (L4)**: CUDA training
- **ZED 2i**: Stereo perception
- **Unitree L2 LiDAR**: 3D fusion

## 5. Infrastructure
- **Datasets**: /Volumes/AIFlowDev/RobotFlowLabs/datasets/ (and /mnt/forge-data/datasets/)
- **ROS2 Bridge**: anima-ros2-bridge
- **Simulator**: anima-Ros2-Gazebo (`docker compose up`)
- **GPU Server**: L4 x8, shared with the wave-10 siblings
- **Artifacts**: /mnt/artifacts-datai/checkpoints/project_hovawart

## 6. Session Log
| Date | Agent | What happened | Next |
|------|-------|---------------|------|
| 2026-04-10 | ANIMA Research Agent | Project scaffolded, mandatory docs created | Read paper, verify, clone repo |
| 2026-04-10 | Codex | Paper read, repo verified, PRD suite generated, initial SafeLand scaffold | Real segmentation weights path, complete ROS2/API layers, reproduce on available data |
| 2026-04-11 | Claude Opus 4.6 | PRDs 02-07 built end-to-end in 5 commits; tests 25 passing; hero image generated; eval + training stubs in place; nothing launched on GPU per NIGHTHAWK rule | Training when GPU gate clears |
