# HOVAWART — Execution Ledger

Resume rule: Read this file COMPLETELY before writing any code.
This project covers exactly ONE paper: SafeLand: Safe Autonomous Landing with Bayesian Semantic Mapping.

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
- **Verification status**: PARTIAL

## 2a. Verification Findings
- Paper PDF exists locally and was read end-to-end on 2026-04-10.
- The paper describes a coherent system pipeline: SegFormer MiT-B3 semantic segmentation, metric ground projection, Bayesian filtering with semantic decay (`alpha = 0.1`), distance-transform landing spot selection (`rsafe = 3 m`), and a three-stage behavior tree.
- The GitHub repo exists but is not a runnable reference implementation yet. Current state: one `preprint` commit, README only, no code, no weights, no environment file.
- The paper reports system-level metrics but omits a complete training recipe for the segmentation model in the paper text. Backbone choice is specified; optimizer schedule and data recipe are not fully specified.
- Shared dataset volume currently exposes `visdrone`; the full seven-dataset segmentation bundle is not yet clearly staged.
- No independent reproduction was found during the initial check on 2026-04-10. This is expected given the paper is brand new, but it still lowers reproducibility confidence.
- Verdict: DO NOT kill the project. Build the system scaffold from the paper, but treat paper-faithful training reproduction as blocked pending code / weight release or author clarification.

## 3. Datasets

### Required for this paper
| Dataset | Size | URL | Format | Phase Needed |
|---------|------|-----|--------|-------------|
| 1.8M Mega UAV | ~1.8M imgs | Internal | YOLO format | Phase 2-3 |
| VisDrone | ~10K imgs | github.com/VisDrone | COCO | Phase 2 |
| UAVDT | ~80K frames | uavdt.github.io | MOT | Phase 2 |

### Check shared volume first
/Volumes/AIFlowDev/RobotFlowLabs/datasets/
Many datasets are shared across projects. Check before downloading.

### Download
`bash scripts/download_data.sh`

## 4. Hardware
- **Mac Studio M-series**: MLX development
- **GPU Server (Vast.ai)**: CUDA training
- **ZED 2i**: Stereo perception
- **Unitree L2 LiDAR**: 3D fusion

## 5. Infrastructure
- **Datasets**: /Volumes/AIFlowDev/RobotFlowLabs/datasets/
- **ROS2 Bridge**: anima-ros2-bridge
- **Simulator**: anima-Ros2-Gazebo (`docker compose up`)
- **GPU Server**: Vast.ai RTX 4090

## 6. Active Execution Backlog
- [x] Read paper completely
- [x] Check reference repo (clone, inspect current status)
- [x] Verify reported metrics are plausible at system level
- [x] Check for independent reproductions
- [x] Identify required datasets
- [x] Check shared dataset volume for existing data
- [x] Write initial dataset inventory script
- [x] Design module architecture (update PRD.md)
- [x] Implement Phase 1: scaffold + synthetic tests
- [ ] Implement Phase 2: reproduce on reference dataset
- [ ] Implement Phase 3: adapt to our hardware
- [ ] Implement Phase 4: integration (ROS2 + Simulator + Docker)

## 7. Session Log
| Date | Agent | What happened | Next |
|------|-------|---------------|------|
| 2026-04-10 | ANIMA Research Agent | Project scaffolded, mandatory docs created | Read paper, verify, clone repo |
| 2026-04-10 | Codex | Read paper, verified repo and datasets, generated PRD suite, created initial SafeLand implementation scaffold, documented red flags | Add real segmentation weights path, complete ROS2/API layers, reproduce on available data |
