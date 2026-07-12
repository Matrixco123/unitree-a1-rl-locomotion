"""Contact-creep test: does noslip_iterations stop the passive drift?

Uses kp=40, kd=2 (best gains from sweep). Zero-action hold, 300 steps.
NOTE: reset() rebuilds the model, so noslip must be set AFTER reset.
"""
import numpy as np
import mujoco
from env import A1StandEnv

NOSLIP_VALUES = [0, 3, 10, 30]

env = A1StandEnv()
env.forced_terrain = "flat"
env.rsi_prob = 0.0
env.kp, env.kd = 40.0, 2.0

print(f"{'noslip':>7} | {'final_x':>8} {'final_y':>8} "
      f"{'mean_h':>7} {'fell':>5}")
print("-" * 45)

for ns in NOSLIP_VALUES:
    env.reset()
    env.model.opt.noslip_iterations = ns   # after reset (model was rebuilt)

    env.data.qpos[:] = 0.0
    env.data.qpos[2] = env.TARGET_HEIGHT + 0.01
    env.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    env.data.qpos[7:] = env.default_pose
    env.data.qvel[:] = 0.0
    env.prev_action = np.zeros(env.act_dim)
    env.actuator_noise = np.ones(env.act_dim)
    mujoco.mj_forward(env.model, env.data)

    heights, fell = [], False
    for t in range(300):
        obs, r, term, trunc, info = env.step(np.zeros(env.act_dim))
        heights.append(env.data.qpos[2])
        if term:
            fell = True
            break

    x, y = env.data.qpos[0], env.data.qpos[1]
    print(f"{ns:7d} | {x:+8.3f} {y:+8.3f} "
          f"{np.mean(heights):7.3f} {str(fell):>5}")

print("\nnoslip=0 is the baseline (expect ~-1.4m drift).")
print("If drift collapses to ~0 at noslip 3-10, creep was the cause.")
