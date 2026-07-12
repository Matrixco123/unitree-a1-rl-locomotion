"""Continuous sit->stand->walk demo on ONE terrain in a SINGLE viewer
window -- so you maximize ONCE, then screen-record (Win+Alt+R) as long as
you like. The terrain/model is built once and reused; between runs the
robot is re-sat in place (no terrain reload), so the window never closes.

Usage:  python show_walk.py flat      (or slope / rough / stairs)
Close the window to stop.
"""
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env import A1StandEnv
from env_walk import A1WalkEnv

TERRAIN = sys.argv[1] if len(sys.argv) > 1 else "flat"

CTRL_DT          = 0.02
MAX_STAND_STEPS  = 300
WALK_STEPS       = 300
SETTLE_STEPS     = 40
STAND_CTRL_DELTA = 0.02
WALK_CTRL_DELTA  = 0.075
STAND_GATE_H     = 0.31
WALK_CMD         = 0.40

stand_model = PPO.load("a1_stand")
walk_model  = PPO.load("a1_walk")
vn_stand = VecNormalize.load("a1_vecnorm.pkl", DummyVecEnv([lambda: A1StandEnv()]))
vn_stand.training = False
vn_walk = VecNormalize.load("a1_walk_vecnorm.pkl", DummyVecEnv([lambda: A1WalkEnv()]))
vn_walk.training = False


def stand_single_obs(data):
    R = data.xmat[1].reshape(3, 3)
    grav = R.T @ np.array([0.0, 0.0, -1.0])
    return np.concatenate([data.qpos[7:], data.qvel[6:], grav,
                           data.qvel[3:6], data.qvel[0:3]]).astype(np.float32)


sim = A1WalkEnv()
sim.forced_terrain = TERRAIN
sim.rsi_prob = 0.0
sim.max_steps = 10 ** 9
A1StandEnv.reset(sim)          # builds terrain + model ONCE


def soft_sit():
    """Re-sit the robot on the EXISTING model (no terrain reload, so the
    viewer window stays alive)."""
    mujoco.mj_resetData(sim.model, sim.data)
    if   TERRAIN == "stairs":
        sim.data.qpos[2] = np.random.uniform(0.13, 0.17)
        sim.data.qpos[0] = np.random.uniform(-0.06, 0.06)
    elif TERRAIN == "slope":
        sim.data.qpos[2] = np.random.uniform(0.06, 0.11)
    elif TERRAIN == "rough":
        sim.data.qpos[2] = np.random.uniform(0.11, 0.15)
    else:
        sim.data.qpos[2] = np.random.uniform(0.05, 0.09)
    sim.data.qpos[7:]  = sim.sitting_pose + 0.03 * np.random.randn(sim.act_dim)
    sim.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    sim.data.qvel[:]   = 0.0
    sim.prev_action = np.zeros(sim.act_dim)
    sim.prev_ctrl = np.clip(sim.data.qpos[7:].copy(),
                            sim.model.actuator_ctrlrange[:, 0],
                            sim.model.actuator_ctrlrange[:, 1])
    sim.data.ctrl[:] = sim.prev_ctrl
    for _ in range(100):
        mujoco.mj_step(sim.model, sim.data)
    sim.data.qvel[:] = 0.0
    sim._support_z = sim._ground_z_below()
    sim.step_count = 0
    sim._prev_foot_xy = np.zeros((4, 2))
    sim._air_time = np.zeros(4)
    sim._stance_time = np.zeros(4)
    sim._prev_contact = set()
    sim.obs_history = None


def sync(viewer):
    t = time.perf_counter()
    viewer.sync()
    time.sleep(max(0.0, CTRL_DT - (time.perf_counter() - t)))


with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    viewer.cam.trackbodyid = 1
    viewer.cam.distance = 2.8      # zoomed out a bit
    viewer.cam.azimuth = 102       # mostly side, just slightly diagonal
    viewer.cam.elevation = -18     # a bit higher / more downward tilt

    while viewer.is_running():
        soft_sit()

        # STAND
        sim.MAX_CTRL_DELTA = STAND_CTRL_DELTA
        hist, stood_for = None, 0
        for _ in range(MAX_STAND_STEPS):
            if not viewer.is_running():
                break
            s = stand_single_obs(sim.data)
            hist = np.tile(s, (3, 1)) if hist is None else np.vstack([hist[1:], s])
            a, _ = stand_model.predict(
                vn_stand.normalize_obs(hist.flatten().reshape(1, -1)),
                deterministic=True)
            sim.step(np.asarray(a).reshape(-1))
            sync(viewer)
            h = sim.data.qpos[2] - getattr(sim, "_support_z", 0.0)
            if h > STAND_GATE_H and -sim._projected_gravity()[2] > 0.9:
                stood_for += 1
                if stood_for >= 5:
                    break
            else:
                stood_for = 0

        # SETTLE
        sim.MAX_CTRL_DELTA = WALK_CTRL_DELTA
        sim.obs_history = None
        sim.cmd_vx = 0.0
        for _ in range(SETTLE_STEPS):
            if not viewer.is_running():
                break
            a, _ = walk_model.predict(
                vn_walk.normalize_obs(sim.get_obs().reshape(1, -1)),
                deterministic=True)
            sim.step(np.asarray(a).reshape(-1))
            sync(viewer)

        # WALK
        sim.cmd_vx = WALK_CMD
        for _ in range(WALK_STEPS):
            if not viewer.is_running():
                break
            a, _ = walk_model.predict(
                vn_walk.normalize_obs(sim.get_obs().reshape(1, -1)),
                deterministic=True)
            _, _, term, _, _ = sim.step(np.asarray(a).reshape(-1))
            sync(viewer)
            if term:
                break
