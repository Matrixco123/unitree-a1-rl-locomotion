"""Statue test + solver-config sweep: is the drift from the PD loop or
from the contact solver?

MODES:
  statue = joints locked with huge damping, zero torque. No control loop
           exists, so any drift is a contact/solver artifact.
  pd     = normal zero-action PD hold (kp=40, kd=2).

CONFIGS sweep MuJoCo's friction-cone model. Pyramidal cone + impratio=1
(the default) is a known cause of tangential skating in locomotion sims;
elliptic + impratio 10-100 is the standard fix.
"""
import numpy as np
import mujoco
from env import A1StandEnv

POSE = np.array([0.0, 0.67, -1.30] * 4)
SPAWN_H = 0.34

CONFIGS = [
    ("pyramidal ip=1 (default)", mujoco.mjtCone.mjCONE_PYRAMIDAL, 1.0),
    ("elliptic  ip=10",          mujoco.mjtCone.mjCONE_ELLIPTIC, 10.0),
    ("elliptic  ip=100",         mujoco.mjtCone.mjCONE_ELLIPTIC, 100.0),
]

env = A1StandEnv()
env.forced_terrain = "flat"
env.rsi_prob = 0.0
env.default_pose = POSE

print(f"{'config':<26} {'mode':<7} | {'drift_x':>8} {'drift_y':>8} "
      f"{'mean|vx|':>8} {'fell':>5}")
print("-" * 70)

for cfg_name, cone, impratio in CONFIGS:
    for mode in ["statue", "pd"]:
        env.reset()
        env.model.opt.cone = cone
        env.model.opt.impratio = impratio

        if mode == "statue":
            env.kp, env.kd = 0.0, 0.0
            env.model.dof_damping[6:] = 1000.0   # freeze the joints
        else:
            env.kp, env.kd = 40.0, 2.0

        env.data.qpos[:] = 0.0
        env.data.qpos[2] = SPAWN_H
        env.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        env.data.qpos[7:] = POSE
        env.data.qvel[:] = 0.0
        env.prev_action = np.zeros(env.act_dim)
        env.actuator_noise = np.ones(env.act_dim)
        mujoco.mj_forward(env.model, env.data)

        fell = False
        for t in range(50):
            obs, r, term, trunc, info = env.step(np.zeros(env.act_dim))
            if term:
                fell = True
                break

        if fell:
            print(f"{cfg_name:<26} {mode:<7} | {'--':>8} {'--':>8} "
                  f"{'--':>8} {str(True):>5}")
            continue

        x0, y0 = env.data.qpos[0], env.data.qpos[1]
        vxs = []
        for t in range(250):
            obs, r, term, trunc, info = env.step(np.zeros(env.act_dim))
            vxs.append(abs(env.data.qvel[0]))
            if term:
                fell = True
                break

        dx = env.data.qpos[0] - x0
        dy = env.data.qpos[1] - y0
        print(f"{cfg_name:<26} {mode:<7} | {dx:+8.3f} {dy:+8.3f} "
              f"{np.mean(vxs):8.3f} {str(fell):>5}")

print("""
Reading:
  statue drifts on default, holds on elliptic -> solver artifact, fix is
      cone/impratio in _load_terrain.
  statue holds everywhere, pd drifts         -> PD loop is the pump.
  statue drifts everywhere                   -> deeper model issue.""")
