"""Diagnose rough-terrain spawn penetration: does the folded sit pose start
the legs inside the ground? Reports base/foot heights and the deepest contact
penetration right after reset (which already runs a 100-step settle).

Read the output:
  deepest_pen  ~  0     -> feet resting ON the terrain (good)
  deepest_pen  <  -0.01 -> something is jammed below the surface (penetration)
  nan=True              -> the contact solver blew up (stiff contact + deep start)
"""
import numpy as np
from env_walk import A1WalkEnv

env = A1WalkEnv()
env.forced_terrain = "rough"
env.rsi_prob = 0.0

for trial in range(6):
    env.reset()
    d = env.data
    base_z = float(d.qpos[2])
    foot_z = [float(d.geom_xpos[g][2]) for g in env.foot_geom_ids.values()]
    pens = [d.contact[i].dist for i in range(d.ncon)]
    deepest = float(min(pens)) if pens else 0.0
    nan = not np.all(np.isfinite(d.qpos))
    print(f"trial {trial}: base_z={base_z:.3f}  "
          f"min_foot_z={min(foot_z):.3f}  ncon={d.ncon}  "
          f"deepest_pen={deepest:+.4f}  nan={nan}")
