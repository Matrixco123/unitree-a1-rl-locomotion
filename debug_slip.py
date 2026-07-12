"""Slip-vs-step test: are the feet sliding in contact, or micro-stepping?

Zero-action hold at Unitree nominal pose (0.9, -1.8), kp=40 kd=2.
Logs: base x/vx, trunk pitch (grav[0]), feet-up count, FR foot world x,
contact count. Also dumps timestep + friction of floor and foot geoms
to check the terrain-merge didn't break physics settings.

Read it like this:
  feet_up mostly 0, FRcalf_x smoothly decreasing  -> feet SLIDE (friction bug)
  feet_up flickering 1-2, FRcalf_x moves in jumps -> MICRO-STEPPING (control
                                                     limit cycle)
"""
import numpy as np
import mujoco
from env import A1StandEnv

env = A1StandEnv()
env.forced_terrain = "flat"
env.rsi_prob = 0.0
env.kp, env.kd = 40.0, 2.0
pose = np.array([0.0, 0.9, -1.8] * 4)
env.default_pose = pose
env.reset()

print(f"timestep: {env.model.opt.timestep}")

floor_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
if floor_gid != -1:
    print(f"floor friction: {env.model.geom_friction[floor_gid]}")

fr_calf = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "FR_calf")
for g in range(env.model.ngeom):
    if env.model.geom_bodyid[g] == fr_calf:
        gname = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, g)
        print(f"FR_calf geom '{gname}': friction="
              f"{env.model.geom_friction[g]}  size={env.model.geom_size[g]}")

# perfect standing spawn at this pose's settle height (~0.27)
env.data.qpos[:] = 0.0
env.data.qpos[2] = 0.28
env.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
env.data.qpos[7:] = pose
env.data.qvel[:] = 0.0
env.prev_action = np.zeros(env.act_dim)
env.actuator_noise = np.ones(env.act_dim)
mujoco.mj_forward(env.model, env.data)

print(f"\n{'t':>4} {'x':>7} {'vx':>7} {'pitch_g':>8} {'feet_up':>7} "
      f"{'FRcalf_x':>9} {'ncon':>5}")
for t in range(300):
    obs, r, term, trunc, info = env.step(np.zeros(env.act_dim))
    if t % 15 == 0 or term:
        grav = env._projected_gravity()
        print(f"{t:4d} {env.data.qpos[0]:+7.3f} {env.data.qvel[0]:+7.3f} "
              f"{grav[0]:+8.3f} {env._feet_up:7d} "
              f"{env.data.xpos[fr_calf, 0]:+9.3f} {env.data.ncon:5d}")
    if term or trunc:
        break
