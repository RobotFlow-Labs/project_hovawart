# HOVAWART — Training Report

> Module: **HOVAWART** (Wave-10 WARDOG #14)
> Paper: _SafeLand: Safe Autonomous Landing with Bayesian Semantic Mapping_ (arXiv 2603.17430)
> Report generated: 2026-04-11
> Status: **BUILD READY, TRAINING BLOCKED**

## 1. Executive Summary

HOVAWART is the Wave-10 safe-landing module.  The full SafeLand system is
implemented end-to-end (segmentation, metric projection, Bayesian mapper,
landing selector, behavior tree, FastAPI + ROS2 + Docker) and exercised
through 21 unit / integration tests.  Training is **not** launched yet
because:

1. GPUs 2-7 are reserved for NIGHTHAWK mega-dataset generation (runtime
   several days, completion mid next week).
2. SafeLand segmentation weights are not publicly released yet.
3. The full seven-dataset paper training bundle is not yet fully staged.

The module is build-ready: as soon as any of the three gates above clears,
`scripts/train.py` can be switched from the BLOCKED stub to a real
SegFormer MiT-B3 finetune loop without any other code changes.

## 2. Build State

| Area | Status | Notes |
|---|---|---|
| Core pipeline | DONE | segmentation, mapping, landing selector, behavior |
| Dual compute (CUDA + MLX + CPU) | DONE | `ANIMA_BACKEND` env + `--backend` CLI flag |
| SafeLand SegFormer adapter | DONE | lazy torch import, graceful weight fallback |
| YOLO26 human-veto fusion | DONE | optional, box-based, pre-registration |
| Evaluation harness (PRD-04) | DONE | `scripts/evaluate_public_data.py` + EVAL_REPORT.md |
| FastAPI serving (PRD-05) | DONE | `/health`, `/ready`, `/predict`, docker-compose.serve.yml |
| ROS2 node (PRD-06) | DONE | `src/anima_hovawart/ros2_node.py` + launch file |
| anima_module.yaml | DONE | manifest with entrypoints, gates, dataset list |
| Training entry (PRD-04/07) | STUB | `scripts/train.py --dry-run` prints resolved plan |
| TensorRT export (PRD-07) | DONE (plan) | `scripts/export_trt.py` staged — waits on weights |
| Runtime readiness probe | DONE | `scripts/check_runtime.py --json` |
| Tests | 21 passing | config, mapping, landing, segmentation, behavior, pipeline, api |

## 3. Reproducibility Posture

The paper reports 70.22 mIoU on the seven-dataset aerial bundle and
95% field landing success.  HOVAWART cannot reproduce those numbers until:

- SafeLand authors release weights, **or**
- We fine-tune SegFormer MiT-B3 ourselves on the full dataset bundle
  (requires completing the dataset inventory).

Until then, the evaluation harness runs the full pipeline on deterministic
synthetic frames so we still get a regression signal for the mapping,
landing, and behavior code paths.

## 4. Resource Plan When Training Is Unblocked

Per `rules/gpu_memory.md` and the L4 VRAM budget (23 GB per GPU):

- Target batch size: auto-detect via `scripts/find_batch_size.py`
  (falls back to `config.compute.batch_size_cuda = 16`).
- Target VRAM usage: 14-18 GB per GPU (60-80%).
- Checkpoint output: `/mnt/artifacts-datai/checkpoints/project_hovawart`.
- Log output: `/mnt/artifacts-datai/logs/project_hovawart`.
- Launch command (planned):
  ```bash
  PYTHONPATH="" CUDA_VISIBLE_DEVICES=0 \
    nohup .venv/bin/python scripts/train.py \
      --config configs/default.toml \
      --epochs 100 \
      --output-dir /mnt/artifacts-datai/checkpoints/project_hovawart \
      > /mnt/artifacts-datai/logs/project_hovawart/train.log 2>&1 &
  disown
  ```

## 5. Known Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Author weights never released | high | Reproduce training from SegFormer pretrained backbone on seven-dataset bundle |
| Dataset bundle incomplete | high | Start with VisDrone + UAVid, document deltas in EVAL_REPORT |
| NIGHTHAWK GPU contention | medium | Wait for DONE.flag on `/mnt/train-data/datasets/nighthawk_mega_highres/` |
| Paper lacks full recipe | medium | Use config-documented defaults; tune LR/epochs after first baseline |
| Flat-ground assumption | high | Documented limitation in PRD.md §10, not in scope for Shenzhen demo |

## 6. Next Actions

1. Wait for NIGHTHAWK `DONE.flag` or free GPUs 0/1.
2. Clone SafeLand GitHub repo once it has weights (watch upstream).
3. Swap `scripts/train.py` stub for the real finetune loop.
4. Re-run `scripts/evaluate_public_data.py` against staged data and
   regenerate EVAL_REPORT.md with real mIoU numbers.
5. Run `scripts/export_trt.py --stage all` for the deployment path.
