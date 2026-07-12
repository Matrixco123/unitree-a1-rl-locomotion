"""Why won't the walker start on rough from the stood-up state?

Reproduces the chain (sit -> stand -> settle) on rough, then commands forward
and logs, per step: how many feet are OFF the ground, the base forward speed,
the height, and the size of the action the policy is emitting.

Reading it:
  feet_up cycles 1-2, action_norm healthy, vx rising  -> policy IS trying, it's
      physically stuck (feet wedged / no traction) -> terrain/contact fix.
  feet_up stays 0, action_norm tiny, vx ~0            -> policy is NOT trying;
      the stood state is out-of-distribution and it defaults to standing
      -> fix is start-state robustness in the walk env (retrain).

For contrast it also runs the walk env's OWN rough spawn (where it walks),
so you can compare the two directly.
"""
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env import A1StandEnv
from env_walk import A1WalkEnv

stand_model = PPO.load("a1_stand")
walk_model  = PPO.load("a1_walk")
vn_stand = VecNormalize.load("a1_vecnorm.pkl", DummyVecEnv([lambda: A1StandEnv()]))
vn_stand.training = False
vn_walk = VecNormalize.load("a1_walk_vecnorm.pkl", DummyVecEnv([lambda: A1WalkEnv()]))
vn_walk.training = False


def stand_single_obs(d):
    R = d.xmat[1].reshape(3, 3)
    g = R.T @ np.array([0.0, 0.0, -1.0])
    return np.concatenate([d.qpos[7:], d.qvel[6:], g,
                           d.qvel[3:6], d.qvel[0:3]]).astype(np.float32)


def feet_up(sim):
    contact = set()
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        for fid in sim.foot_ids:
            if (sim.model.geom_bodyid[c.geom1] == fid
                    or sim.model.geom_bodyid[c.geom2] == fid):
                contact.add(fid)
    return len(sim.foot_ids) - len(contact)


def log_walk(sim, tag):
    print(f"\n--- {tag} | cmd=+0.50 ---")
    sim.cmd_vx = 0.50
    for t in range(40):
        obs_n = vn_walk.normalize_obs(sim.get_obs().reshape(1, -1))
        a, _ = walk_model.predict(obs_n, deterministic=True)
        sim.step(np.asarray(a).reshape(-1))
        if t % 5 == 0:
            h = sim.data.qpos[2] - getattr(sim, "_support_z", 0.0)
            print(f"  t={t:2d}  feet_up={feet_up(sim)}  "
                  f"vx={sim._vx_body:+.3f}  h={h:.3f}  "
                  f"action_norm={np.linalg.norm(a):.3f}")


# ---- Case A: the CHAIN stood state on rough (the failing one) ----
sim = A1WalkEnv()
sim.forced_terrain = "rough"
sim.rsi_prob = 0.0
sim.max_steps = 10 ** 9
A1StandEnv.reset(sim)
sim._prev_foot_xy = np.zeros((4, 2)); sim._air_time = np.zeros(4)
sim._stance_time = np.zeros(4); sim._prev_contact = set()
sim.MAX_CTRL_DELTA = 0.02
hist = None
for _ in range(120):
    s = stand_single_obs(sim.data)
    hist = np.tile(s, (3, 1)) if hist is None else np.vstack([hist[1:], s])
    a, _ = stand_model.predict(vn_stand.normalize_obs(hist.flatten().reshape(1, -1)),
                               deterministic=True)
    sim.step(np.asarray(a).reshape(-1))
    if (sim.data.qpos[2] - getattr(sim, "_support_z", 0.0)) > 0.27:
        break
sim.MAX_CTRL_DELTA = 0.075
sim.obs_history = None
log_walk(sim, "CHAIN stood state on rough")

# ---- Case B: the walk env's OWN rough spawn (where it walks) ----
sim2 = A1WalkEnv()
sim2.forced_terrain = "rough"
sim2.reset()
sim2.MAX_CTRL_DELTA = 0.075
log_walk(sim2, "walk env OWN rough spawn")
