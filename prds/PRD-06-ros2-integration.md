# PRD-06: ROS2 Integration

> Module: HOVAWART | Priority: P1  
> Depends on: PRD-05  
> Status: Planned

## Objective

Integrate HOVAWART into the ANIMA ROS2 stack for landing recommendation and human-safe landing veto.

## Context (from paper)

**Paper reference:** abstract and IV-B.  
The published system is implemented in ROS2 Humble with PX4. HOVAWART must mirror this integration surface.

## Acceptance Criteria

- [ ] ROS2 node subscribes to camera, AGL, and pose inputs
- [ ] ROS2 node publishes landing candidate and landing decision outputs
- [ ] launch file configures backend and model assets
- [ ] simulator bridge path is documented

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|---|---|---|---:|
| `src/anima_hovawart/ros2_node.py` | ROS2 inference wrapper | IV-B | ~140 |
| `launch/hovawart.launch.py` | node launcher | ROS2 deployment | ~35 |
| `anima_module.yaml` | ANIMA manifest | stack integration | ~40 |

## References

- Paper: abstract, IV-B
- Depends on: PRD-05
- Feeds into: PRD-07
