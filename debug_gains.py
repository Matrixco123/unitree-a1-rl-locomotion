"""PD gain sweep: which (kp, kd) lets the robot passively hold a stand?

For each gain pair: spawn standing on flat, zero action for 300 steps.
Winner = smallest |x| drift with h held near TARGET_HEIGHT (0.31).
Baseline (10, 3) is known bad: drifts -3.4m and sags to 0.27.
"""
import numpy as np
import mujoco
from env import A1StandEnv

GAIN_PAIRS = [
    (10.0, 3.0),   # current baseline (known bad)
    (20.0, 1.0),
    (28.0, 0.7),   # common A1 default
    (40.0, 1.0),
    (40.0, 2.0),
    (60.0, 2.0),
]

env = A1StandEnv()
env.forced_terrain = "flat"
env.rsi_prob = 0.0

print(f"{'kp':>5} {'kd':>5} | {'final_x':>8} {'final_y':>8} "
      f"{'mean_h':>7} {'min_h':>7} {'fell':>5}")
print("-" * 55)

for kp, kd in GAIN_PAIRS:
    env.kp, env.kd = kp, kd
    env.reset()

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
    print(f"{kp:5.1f} {kd:5.1f} | {x:+8.3f} {y:+8.3f} "
          f"{np.mean(heights):7.3f} {np.min(heights):7.3f} {str(fell):>5}")

print("\nWinner: smallest |final_x| with mean_h close to 0.31 and fell=False.")
