"""Rolling-friction test: do condim=6 foot contacts stop the passive trot?

At condim=3 (MuJoCo default) rolling friction is IGNORED -> ball feet
roll freely. condim=6 activates torsional + rolling friction.

Tests both poses x three configs. Zero action, kp=40 kd=2,
50 settle steps + 250 measured steps.
"""
import numpy as np
import mujoco
from env import A1StandEnv

POSES = {
    "current (0.67,-1.30)": (np.array([0.0, 0.67, -1.30] * 4), 0.34),
    "unitree (0.90,-1.80)": (np.array([0.0, 0.90, -1.80] * 4), 0.28),
}
CONFIGS = [
    ("condim=3 baseline",      3, None),
    ("condim=6",               6, None),
    ("condim=6 + roll=0.02",   6, (0.05, 0.02)),   # (torsional, rolling)
]

env = A1StandEnv()
env.forced_terrain = "flat"
env.rsi_prob = 0.0
env.kp, env.kd = 40.0, 2.0


def foot_sphere_geoms(env):
    gids = []
    for g in range(env.model.ngeom):
        if (env.model.geom_bodyid[g] in env.foot_ids
                and env.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE):
            gids.append(g)
    return gids


print(f"{'pose':<22} {'config':<22} | {'drift_x':>8} {'drift_y':>8} "
      f"{'mean|vx|':>8} {'fell':>5}")
print("-" * 80)

for pose_name, (pose, spawn_h) in POSES.items():
    env.default_pose = pose
    for cfg_name, condim, fric in CONFIGS:
        env.reset()

        for g in foot_sphere_geoms(env):
            env.model.geom_condim[g] = condim
            if fric is not None:
                env.model.geom_friction[g][1] = fric[0]
                env.model.geom_friction[g][2] = fric[1]

        env.data.qpos[:] = 0.0
        env.data.qpos[2] = spawn_h
        env.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        env.data.qpos[7:] = pose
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
            print(f"{pose_name:<22} {cfg_name:<22} | {'--':>8} {'--':>8} "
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
        print(f"{pose_name:<22} {cfg_name:<22} | {dx:+8.3f} {dy:+8.3f} "
              f"{np.mean(vxs):8.3f} {str(fell):>5}")

print("\nIf condim=6 rows show |drift_x| near 0 and mean|vx| < 0.05, "
      "the caster effect was the cause.")
