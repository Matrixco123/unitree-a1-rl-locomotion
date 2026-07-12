"""Walking evaluation with a full SIT -> STAND -> WALK chain per episode.

Phase 1 stands the robot up from the folded sit spawn with the stand policy
(a1_stand); control then hands off, in the same sim, to the walk policy
(a1_walk) with a sampled forward command. The scoreboard scores the WALK
phase only (command vs achieved velocity, and whether it stayed up).
"""
import time
import numpy as np
import mujoco
import mujoco.viewer

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env import A1StandEnv
from env_walk import A1WalkEnv

PLAYBACK_SPEED       = 1.0
CTRL_DT              = 0.02
EPISODES_PER_TERRAIN = 4
MAX_STAND_STEPS      = 300     # rough sometimes needs >150 to fully rise;
                               # a low hand-off makes the walker stall at x=0
WALK_STEPS           = 300
STAND_CTRL_DELTA     = 0.02    # rate limit during stand-up: a1_stand was trained
                               # at 0.02; the walk env's 0.075 made the rise pop up
                               # too fast. Lower this (e.g. 0.015) for a slower rise.
WALK_CTRL_DELTA      = 0.075   # rate limit restored for the walk phase
SETTLE_STEPS         = 40      # walk policy holds a stand-still stance after the
                               # hand-off, before moving, to kill the transition jerk.
                               # (Longer windows don't rescue a low hand-off: the
                               # walk policy relaxes down, never climbs -- measured.)

stand_model = PPO.load("a1_stand")
walk_model  = PPO.load("a1_walk")
vn_stand = VecNormalize.load("a1_vecnorm.pkl", DummyVecEnv([lambda: A1StandEnv()]))
vn_stand.training = False
vn_walk = VecNormalize.load("a1_walk_vecnorm.pkl", DummyVecEnv([lambda: A1WalkEnv()]))
vn_walk.training = False


def stand_single_obs(data):
    """33-dim STAND per-frame obs read from shared sim data (mirrors
    A1StandEnv.get_obs, minus history stacking)."""
    R = data.xmat[1].reshape(3, 3)
    grav = R.T @ np.array([0.0, 0.0, -1.0])
    return np.concatenate([data.qpos[7:], data.qvel[6:], grav,
                           data.qvel[3:6], data.qvel[0:3]]).astype(np.float32)


def sync(viewer):
    t = time.perf_counter()
    viewer.sync()
    time.sleep(max(0.0, CTRL_DT / PLAYBACK_SPEED - (time.perf_counter() - t)))


sim = A1WalkEnv()
stats = {t: {"err": [], "done": 0} for t in ["flat", "slope", "rough", "stairs"]}
episode = 0

for terrain in ["flat", "slope", "rough", "stairs"]:
    for _ in range(EPISODES_PER_TERRAIN):
        episode += 1
        sim.forced_terrain = terrain
        sim.rsi_prob = 0.0          # start FULLY sitting
        sim.max_steps = 10 ** 9     # never truncate mid-chain
        A1StandEnv.reset(sim)       # sit spawn on this terrain
        # seed the walk-reward bookkeeping the stand reset didn't create
        sim._prev_foot_xy = np.zeros((4, 2))
        sim._air_time = np.zeros(4)
        sim._stance_time = np.zeros(4)
        sim._prev_contact = set()

        with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = 1
            viewer.cam.distance = 2.5
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -20

            # ---- Phase 1: STAND UP ----
            sim.MAX_CTRL_DELTA = STAND_CTRL_DELTA   # pace the rise as trained
            hist = None
            stood_for = 0
            for _ in range(MAX_STAND_STEPS):
                s = stand_single_obs(sim.data)
                hist = (np.tile(s, (3, 1)) if hist is None
                        else np.vstack([hist[1:], s]))
                obs_n = vn_stand.normalize_obs(hist.flatten().reshape(1, -1))
                a, _ = stand_model.predict(obs_n, deterministic=True)
                sim.step(np.asarray(a).reshape(-1))
                sync(viewer)
                h = sim.data.qpos[2] - getattr(sim, "_support_z", 0.0)
                # hand off only once FULLY stood. Measured: hand-offs at
                # h>=0.312 always walk; h<=0.301 always stall. The old 0.30
                # gate let marginal 0.300-0.301 stands through -> rough stalls.
                # Gate at 0.31 sits in the clean gap between the two.
                if h > 0.31 and -sim._projected_gravity()[2] > 0.9:
                    stood_for += 1
                    if stood_for >= 5:
                        break
                else:
                    stood_for = 0

            # ---- Transition: hand off to the walk policy at cmd=0 so it
            # settles into its walking stance BEFORE moving. Without this the
            # stand->walk switch (policy change + rate-limit jump 0.02->0.075)
            # jerks the robot off its heading -- bends the path on flat/slope
            # and jams a foot into a mound on rough. ----
            sim.MAX_CTRL_DELTA = WALK_CTRL_DELTA
            sim.obs_history = None          # re-prime walk obs from standing
            sim.cmd_vx = 0.0
            for _ in range(SETTLE_STEPS):
                obs_n = vn_walk.normalize_obs(sim.get_obs().reshape(1, -1))
                a, _ = walk_model.predict(obs_n, deterministic=True)
                sim.step(np.asarray(a).reshape(-1))
                sync(viewer)

            # now command forward (10% stand still, like the walk env)
            cmd = (0.0 if np.random.rand() < 0.10
                   else float(np.random.uniform(0.25, 0.55)))
            sim.cmd_vx = cmd

            # ---- Phase 2: WALK ----
            vxs, fell = [], False
            for _ in range(WALK_STEPS):
                obs_n = vn_walk.normalize_obs(sim.get_obs().reshape(1, -1))
                a, _ = walk_model.predict(obs_n, deterministic=True)
                _, _, terminated, _, _ = sim.step(np.asarray(a).reshape(-1))
                vxs.append(sim._vx_body)
                sync(viewer)
                if terminated:
                    fell = True
                    break

        avg_vx = float(np.mean(vxs)) if vxs else 0.0
        err = abs(avg_vx - cmd)
        stats[terrain]["err"].append(err)
        if not fell:
            stats[terrain]["done"] += 1
        print(f"[ep {episode:2d} | {terrain:6s}] cmd={cmd:+.2f}  "
              f"avg_vx={avg_vx:+.2f}  err={err:.2f}  "
              f"x={sim.data.qpos[0]:+.2f}  {'FELL' if fell else 'ok'}")

print("\n" + "=" * 60)
print("SIT -> STAND -> WALK RESULTS")
print("=" * 60)
for terrain, s in stats.items():
    err = np.mean(s["err"]) if s["err"] else float("nan")
    print(f"{terrain:<8} | full walks {s['done']}/{EPISODES_PER_TERRAIN} "
          f"| avg |vx - cmd| = {err:.3f} m/s")
print("=" * 60)
