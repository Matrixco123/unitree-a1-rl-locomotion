"""Reproduce the eval_walk SIT->STAND->WALK chain on rough, headless, and
test the hypothesis: rough stalls happen because the STAND phase times out
below the h>0.30 hand-off gate, so the walker inherits a crouch.

Logs per rough episode:
  stood_ok   : did the stand phase reach h>0.30 (held 5)?  step it hit it
  handoff_h  : trunk height above support at the moment of hand-off
  walk_dx    : how far the walk phase advanced in x  (>0.5 = progressed)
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

MAX_STAND_STEPS = 300
WALK_STEPS      = 300
SETTLE_STEPS    = 40
STAND_CTRL_DELTA = 0.02
WALK_CTRL_DELTA  = 0.075
STAND_GATE_H     = 0.31


def stand_single_obs(data):
    R = data.xmat[1].reshape(3, 3)
    grav = R.T @ np.array([0.0, 0.0, -1.0])
    return np.concatenate([data.qpos[7:], data.qvel[6:], grav,
                           data.qvel[3:6], data.qvel[0:3]]).astype(np.float32)


sim = A1WalkEnv()

for ep in range(10):
    sim.forced_terrain = "rough"
    sim.rsi_prob = 0.0
    sim.max_steps = 10 ** 9
    A1StandEnv.reset(sim)
    sim._prev_foot_xy = np.zeros((4, 2))
    sim._air_time = np.zeros(4)
    sim._stance_time = np.zeros(4)
    sim._prev_contact = set()

    # STAND
    sim.MAX_CTRL_DELTA = STAND_CTRL_DELTA
    hist, stood_for, stood_at = None, 0, -1
    for k in range(MAX_STAND_STEPS):
        s = stand_single_obs(sim.data)
        hist = np.tile(s, (3, 1)) if hist is None else np.vstack([hist[1:], s])
        obs_n = vn_stand.normalize_obs(hist.flatten().reshape(1, -1))
        a, _ = stand_model.predict(obs_n, deterministic=True)
        sim.step(np.asarray(a).reshape(-1))
        h = sim.data.qpos[2] - getattr(sim, "_support_z", 0.0)
        if h > STAND_GATE_H and -sim._projected_gravity()[2] > 0.9:
            stood_for += 1
            if stood_for >= 5:
                stood_at = k
                break
        else:
            stood_for = 0

    handoff_h = sim.data.qpos[2] - getattr(sim, "_support_z", 0.0)
    stood_ok = stood_at >= 0

    # HAND-OFF + SETTLE
    sim.MAX_CTRL_DELTA = WALK_CTRL_DELTA
    sim.obs_history = None
    sim.cmd_vx = 0.0
    for _ in range(SETTLE_STEPS):
        obs_n = vn_walk.normalize_obs(sim.get_obs().reshape(1, -1))
        a, _ = walk_model.predict(obs_n, deterministic=True)
        sim.step(np.asarray(a).reshape(-1))
    post_settle_h = sim.data.qpos[2] - getattr(sim, "_support_z", 0.0)

    # WALK
    cmd = float(np.random.uniform(0.30, 0.55))
    sim.cmd_vx = cmd
    x0 = sim.data.qpos[0]
    for _ in range(WALK_STEPS):
        obs_n = vn_walk.normalize_obs(sim.get_obs().reshape(1, -1))
        a, _ = walk_model.predict(obs_n, deterministic=True)
        _, _, term, _, _ = sim.step(np.asarray(a).reshape(-1))
        if term:
            break
    walk_dx = sim.data.qpos[0] - x0

    tag = "OK   " if walk_dx > 0.5 else "STALL"
    print(f"[{tag}] stood_ok={str(stood_ok):5s}  handoff_h={handoff_h:.3f}  "
          f"post_settle_h={post_settle_h:.3f}  cmd={cmd:.2f}  walk_dx={walk_dx:+.2f}")
