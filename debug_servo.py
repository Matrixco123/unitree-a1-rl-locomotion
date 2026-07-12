"""Final drift test on the FIXED plant: ctrl = target angle (real servo).

Zero-action hold = command default_pose to the kp=100 position servos.
Row 2 additionally gives the servos internal damping (kv=2) in case
kp=100 + joint damping alone rings. Domain randomization undone.

Pass = mean|vx| < 0.02 and |drift_x| < 0.1 (statue-grade stillness).
"""
import numpy as np
import mujoco
from env import A1StandEnv

POSE = np.array([0.0, 0.67, -1.30] * 4)
SPAWN_H = 0.34

env = A1StandEnv()
env.forced_terrain = "flat"
env.rsi_prob = 0.0
env.default_pose = POSE

print(f"{'config':<18} | {'drift_x':>8} {'drift_y':>8} {'mean|vx|':>8} "
      f"{'mean_h':>7} {'fell':>5}")
print("-" * 60)

for name, kv in [("servo kv=0", 0.0), ("servo kv=2", 2.0)]:
    env.reset()
    env.model.body_mass[:] = env.default_mass
    env.model.geom_friction[:] = env.default_friction
    env.actuator_noise = np.ones(env.act_dim)
    if kv > 0:
        env.model.actuator_biasprm[:, 2] = -kv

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
        print(f"{name:<18} | {'--':>8} {'--':>8} {'--':>8} {'--':>7} "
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
    print(f"{name:<18} | {dx:+8.3f} {dy:+8.3f} {np.mean(vxs):8.3f} "
          f"{np.mean(hs):7.3f} {str(fell):>5}")

print("\nPass: mean|vx| < 0.02, |drift_x| < 0.1. The mean_h that prints "
      "is the plant's true standing height -> new TARGET_HEIGHT.")
