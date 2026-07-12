"""Diagnose WHY rough walk episodes stall. Headless, no viewer.

Spawns the walk policy standing on rough (walk env reset), commands a
forward velocity, and runs. If the base fails to advance in x, it logs,
for the episode, what each foot is doing:
  - obstacle-contact steps: how many steps each foot spent touching a
    ROCK/MOUND geom (name starts with 'rock_' or 'mound_') rather than
    the flat 'floor'  -> a real obstacle catch
  - mean foot lift above the support level  -> low = not clearing

Reading:
  STALL + a foot with many obstacle-contact steps  -> obstacle catch
  STALL + all feet ~floor, low lift, ~0 vx         -> control stall
  OK                                                -> fine
"""
import numpy as np
import mujoco
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from env_walk import A1WalkEnv


def geom_name(model, gid):
    n = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
    return n if n else "unnamed"


walk_model = PPO.load("a1_walk")
vn = VecNormalize.load("a1_walk_vecnorm.pkl", DummyVecEnv([lambda: A1WalkEnv()]))
vn.training = False

sim = A1WalkEnv()
sim.forced_terrain = "rough"
labels = ["FR", "FL", "RR", "RL"]     # order of sim.foot_ids

N_EPISODES = 10
STEPS = 250

for ep in range(N_EPISODES):
    sim.reset()
    sim.cmd_vx = float(np.random.uniform(0.30, 0.55))
    x0 = sim.data.qpos[0]

    vxs = []
    caught = {l: 0 for l in labels}
    lifts = {l: [] for l in labels}

    for t in range(STEPS):
        obs_n = vn.normalize_obs(sim.get_obs().reshape(1, -1))
        a, _ = walk_model.predict(obs_n, deterministic=True)
        sim.step(np.asarray(a).reshape(-1))
        vxs.append(sim._vx_body)

        touching = {l: [] for l in labels}
        for i in range(sim.data.ncon):
            c = sim.data.contact[i]
            b1 = sim.model.geom_bodyid[c.geom1]
            b2 = sim.model.geom_bodyid[c.geom2]
            for j, fid in enumerate(sim.foot_ids):
                other = None
                if b1 == fid:
                    other = c.geom2
                elif b2 == fid:
                    other = c.geom1
                if other is not None:
                    touching[labels[j]].append(geom_name(sim.model, other))

        for j, fid in enumerate(sim.foot_ids):
            g = sim.foot_geom_ids.get(fid)
            if g is not None:
                lifts[labels[j]].append(
                    sim.data.geom_xpos[g][2] - getattr(sim, "_support_z", 0.0))
            names = touching[labels[j]]
            if names and any(not n.startswith("floor") for n in names):
                caught[labels[j]] += 1

    dx = sim.data.qpos[0] - x0
    tag = "OK   " if dx > 0.5 else "STALL"
    catch_str = "  ".join(f"{l}:{caught[l]:3d}" for l in labels)
    lift_str = "  ".join(f"{l}:{np.mean(lifts[l]):.3f}" for l in labels)
    print(f"[{tag}] cmd={sim.cmd_vx:.2f}  dx={dx:+.2f}  mean_vx={np.mean(vxs):+.2f}")
    print(f"        obstacle-contact steps (of {STEPS}):  {catch_str}")
    print(f"        mean foot lift above support:         {lift_str}")
