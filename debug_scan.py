"""Verify the terrain height-scan ("scandots") sensor BEFORE wiring it into
the policy. Prints the 5x5 scan grid at the standing spawn on each terrain.

Expected:
  flat   -> all values ~0.00 (flat ground under and around the robot)
  slope  -> a gradient: values grow (or shrink) along the forward rows
  rough  -> scattered positive bumps where rocks/mounds rise above the base
If flat is not ~0, the raycast reference is off and we fix that before training.
"""
import numpy as np
from env_walk import A1WalkEnv

np.set_printoptions(precision=3, suppress=True)

env = A1WalkEnv()
for terrain in ["flat", "slope", "rough"]:
    env.forced_terrain = terrain
    env.reset()
    scan = env.height_scan()                     # no noise for inspection
    grid = scan.reshape(env.SCAN_X.size, env.SCAN_Y.size)
    print(f"\n=== {terrain} ===")
    print(f"rows = forward offsets {list(env.SCAN_X)} m")
    print(f"cols = lateral offsets {list(env.SCAN_Y)} m")
    print(grid)
    print(f"min {scan.min():+.3f}  max {scan.max():+.3f}  "
          f"mean {scan.mean():+.3f}")
