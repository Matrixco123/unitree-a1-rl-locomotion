"""Zero-action hold test: does the robot drift backward with NO policy?

Spawns the robot standing (default pose, target height) on flat ground,
commands zero action (= hold default pose) for 300 control steps,
and logs x/y drift. If it drifts backward passively, the drift is
mechanical (pose/COM/friction). If it holds still, the drift is a
learned policy habit.
"""
import numpy as np
import mujoco
from env import A1StandEnv

env = A1StandEnv()
env.forced_terrain = "flat"
env.rsi_prob = 0.0
env.reset()

# Perfect standing spawn, no randomization
env.data.qpos[:] = 0.0
env.data.qpos[2] = env.TARGET_HEIGHT + 0.01
env.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
env.data.qpos[7:] = env.default_pose
env.data.qvel[:] = 0.0
env.prev_action = np.zeros(env.act_dim)
env.actuator_noise = np.ones(env.act_dim)  # no actuator randomization
mujoco.mj_forward(env.model, env.data)

print(f"start: x={env.data.qpos[0]:+.3f}  y={env.data.qpos[1]:+.3f}  "
      f"h={env.data.qpos[2]:.3f}")

for t in range(300):
    obs, r, term, trunc, info = env.step(np.zeros(env.act_dim))
    if t % 25 == 0 or term:
        x, y, h = env.data.qpos[0], env.data.qpos[1], env.data.qpos[2]
        vx = env.data.qvel[0]
        print(f"t={t:3d}  x={x:+.3f}  y={y:+.3f}  h={h:.3f}  "
              f"vx={vx:+.3f}  term={term}")
    if term or trunc:
        break

x, y = env.data.qpos[0], env.data.qpos[1]
print(f"\nfinal displacement after {t+1} steps ({(t+1)*0.02:.1f}s): "
      f"x={x:+.3f}  y={y:+.3f}")
print("VERDICT: |x| > 0.5 -> mechanical drift (pose/COM/friction).")
print("         |x| < 0.1 -> drift is a learned policy habit.")
