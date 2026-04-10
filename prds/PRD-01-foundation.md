# PRD-01: Foundation

> Module: HOVAWART | Priority: P0  
> Depends on: None  
> Status: Initial scaffold complete

## Objective

Create the configuration, typing, dataset inventory, and backend foundation required to build SafeLand inside ANIMA.

## Context (from paper)

SafeLand is a lightweight, camera-plus-AGL system that does not rely on prior maps or heavy depth sensors.

**Paper reference:** Section III-A and III-B.  
The system uses a single nadir RGB camera, semantic segmentation, and a metrically scaled ground map.

## Acceptance Criteria

- [ ] Configs expose paper constants and ANIMA adaptation knobs
- [ ] Backend detection resolves `mlx`, `cuda`, or `cpu`
- [ ] Dataset inventory script reports staged and missing assets without downloading
- [ ] `uv run pytest tests/test_config.py` passes

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|---|---|---|---:|
| `src/anima_hovawart/config.py` | TOML -> Pydantic config | III-A / III-F | ~120 |
| `src/anima_hovawart/device.py` | dual-compute resolver | ANIMA adaptation | ~50 |
| `configs/default.toml` | defaults and paper constants | III-D / III-F | ~40 |
| `scripts/download_data.sh` | asset inventory | datasets [33]-[39] | ~30 |
| `tests/test_config.py` | config smoke test | — | ~20 |

## Test Plan

```bash
uv run pytest tests/test_config.py -v
python -m anima_hovawart
```

## References

- Paper: III-A, III-B, III-F
- Depends on: None
- Feeds into: PRD-02
