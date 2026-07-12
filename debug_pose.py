"""Pose sweep: which standing pose holds still under zero action?

For each (thigh, calf) candidate: set it as default_pose, spawn high,
let the robot settle 50 steps, then measure drift over the next 250.
kp=40, kd=2 (best gains). Winner = smallest |drift_x| without falling.

(0.67, -1.30) = current pose (known bad, drifts backward)
(0.90, -1.80) = Unitree A1 nominal standing keyframe
"""
import numpy as np
import mujoco
from env import A1StandEnv

POSES = [
    (0.67, -1.30),   # current default (known bad)
    (0.75, -1.50),
    (0.80, -1.60),
    (0.90, -1.80),   # Unitree nominal
    (1.00, -1.90),
]

env = A1StandEnv()
env.forced_terrain = "flat"
env.rsi_prob = 0.0
env.kp, env.kd = 40.0, 2.0

print(f"{'thigh':>6} {'calf':>6} | {'settle_h':>8} {'drift_x':>8} "
      f"{'drift_y':>8} {'fell':>5}")
print("-" * 55)

for thigh, calf in POSES:
    pose = np.array([0.0, thigh, calf] * 4)
    env.default_pose = pose          # zero action now commands this pose
    env.reset()

    env.data.qpos[:] = 0.0
    env.data.qpos[2] = 0.35          # spawn high, let it settle onto feet
    env.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    env.data.qpos[7:] = pose
    env.data.qvel[:] = 0.0
    env.prev_action = np.zeros(env.act_dim)
    env.actuator_noise = np.ones(env.act_dim)
    mujoco.mj_forward(env.model, env.data)

    fell = False
    for t in range(50):              # settle phase
        obs, r, term, trunc, info = env.step(np.zeros(env.act_dim))
        if term:
            fell = True
            break

    if fell:
        print(f"{thigh:6.2f} {calf:6.2f} | {'--':>8} {'--':>8} "
              f"{'--':>8} {str(True):>5}")
        continue

    x0, y0 = env.data.qpos[0], env.data.qpos[1]
    settle_h = env.data.qpos[2]

    heights = []
    for t in range(250):             # measurement phase
        obs, r, term, trunc, info = env.step(np.zeros(env.act_dim))
        heights.append(env.data.qpos[2])
        if term:
            fell = True
            break

    dx = env.data.qpos[0] - x0
    dy = env.data.qpos[1] - y0
    print(f"{thigh:6.2f} {calf:6.2f} | {settle_h:8.3f} {dx:+8.3f} "
          f"{dy:+8.3f} {str(fell):>5}")

print("\nWinner: smallest |drift_x|, fell=False. settle_h becomes the new "
      "TARGET_HEIGHT.")
