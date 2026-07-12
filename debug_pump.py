"""Damping sweep: which dissipation config kills the PD limit-cycle trot?

Statue test proved physics is fine; the PD loop pumps the drift.
Sweep kd, joint damping (dof_damping), armature. Domain randomization
is UNDONE after each reset so rows are comparable.

Target: statue-quality stillness under PD -> mean|vx| < 0.02.
"""
import numpy as np
import mujoco
from env import A1StandEnv

POSE = np.array([0.0, 0.67, -1.30] * 4)
SPAWN_H = 0.34

#          name                 kp    kd   +damping  +armature
CONFIGS = [
    ("baseline kd=2",           40.0,  2.0,  0.0,  0.0),
    ("kd=5",                    40.0,  5.0,  0.0,  0.0),
    ("kd=10",                   40.0, 10.0,  0.0,  0.0),
    ("kd=2 damp=2",             40.0,  2.0,  2.0,  0.0),
    ("kd=2 arm=0.05",           40.0,  2.0,  0.0,  0.05),
    ("kd=5 arm=0.05",           40.0,  5.0,  0.0,  0.05),
    ("kd=5 damp=1 arm=0.05",    40.0,  5.0,  1.0,  0.05),
]

env = A1StandEnv()
env.forced_terrain = "flat"
env.rsi_prob = 0.0
env.default_pose = POSE

env.reset()
print(f"model baseline dof_damping[6:9]: {env.model.dof_damping[6:9]}")
print(f"model baseline armature[6:9]:    {env.model.dof_armature[6:9]}\n")

print(f"{'config':<24} | {'drift_x':>8} {'drift_y':>8} {'mean|vx|':>8} "
      f"{'mean_h':>7} {'fell':>5}")
print("-" * 65)

for name, kp, kd, damp, arm in CONFIGS:
    env.kp, env.kd = kp, kd
    env.reset()

    # undo domain randomization for a fair comparison
    env.model.body_mass[:] = env.default_mass
    env.model.geom_friction[:] = env.default_friction
    env.actuator_noise = np.ones(env.act_dim)

    if damp > 0:
        env.model.dof_damping[6:] = env.model.dof_damping[6:] + damp
    if arm > 0:
        env.model.dof_armature[6:] = env.model.dof_armature[6:] + arm

    env.data.qpos[:] = 0.0
    env.data.qpos[2] = SPAWN_H
    env.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    env.data.qpos[7:] = POSE
    env.data.qvel[:] = 0.0
    env.prev_action = np.zeros(env.act_dim)
    mujoco.mj_forward(env.model, env.data)

    fell = False
    for t in range(50):
        obs, r, term, trunc, info = env.step(np.zeros(env.act_dim))
        if term:
            fell = True
            break

    if fell:
        print(f"{name:<24} | {'--':>8} {'--':>8} {'--':>8} {'--':>7} "
              f"{str(True):>5}")
        continue

    x0, y0 = env.data.qpos[0], env.data.qpos[1]
    vxs, hs = [], []
    for t in range(250):
        obs, r, term, trunc, info = env.step(np.zeros(env.act_dim))
        vxs.append(abs(env.data.qvel[0]))
        hs.append(env.data.qpos[2])
        if term:
            fell = True
            break

    dx = env.data.qpos[0] - x0
    dy = env.data.qpos[1] - y0
    print(f"{name:<24} | {dx:+8.3f} {dy:+8.3f} {np.mean(vxs):8.3f} "
          f"{np.mean(hs):7.3f} {str(fell):>5}")

print("\nWinner: mean|vx| < 0.02 with sane mean_h and fell=False.")
