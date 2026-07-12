"""Render ONE sit->stand->walk episode from FOUR camera angles at once,
tiled into a 2x2 grid, to a single MP4. Same physics, four synchronized
views: side / 3-4 hero / front-on / top-down.

Requires:  pip install imageio imageio-ffmpeg   (cv2 optional, for labels)
Usage:     python render_quad.py flat     (or slope / rough / stairs)
Output:    quad_<terrain>.mp4
"""
import sys
import numpy as np
import mujoco
import imageio

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env import A1StandEnv
from env_walk import A1WalkEnv

try:
    import cv2                       # optional: quadrant labels
    HAVE_CV2 = True
except Exception:
    HAVE_CV2 = False

TERRAIN = sys.argv[1] if len(sys.argv) > 1 else "flat"

# each sub-view; 2x2 tile => 1920x1080 output
SUB_W, SUB_H, FPS = 960, 540, 50

MAX_STAND_STEPS  = 300
WALK_STEPS       = 300
SETTLE_STEPS     = 40
STAND_CTRL_DELTA = 0.02
WALK_CTRL_DELTA  = 0.075
STAND_GATE_H     = 0.31
WALK_CMD         = 0.40

# (label, azimuth, elevation, distance)
VIEWS = [
    ("side",     90,  -15, 2.5),
    ("3/4 hero", 120, -20, 2.3),
    ("front-on", 180, -15, 2.5),
    ("top-down", 90,  -55, 3.0),
]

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


def make_cam(az, el, dist):
    c = mujoco.MjvCamera()
    c.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    c.trackbodyid = 1
    c.azimuth = az
    c.elevation = el
    c.distance = dist
    return c


sim = A1WalkEnv()
sim.forced_terrain = TERRAIN
sim.rsi_prob = 0.0
sim.max_steps = 10 ** 9
A1StandEnv.reset(sim)
# seed the walk-reward bookkeeping the stand reset doesn't create
sim._prev_foot_xy = np.zeros((4, 2))
sim._air_time = np.zeros(4)
sim._stance_time = np.zeros(4)
sim._prev_contact = set()

sim.model.vis.global_.offwidth = SUB_W
sim.model.vis.global_.offheight = SUB_H
renderer = mujoco.Renderer(sim.model, height=SUB_H, width=SUB_W)
opt = mujoco.MjvOption()
cams = [make_cam(az, el, d) for (_, az, el, d) in VIEWS]
labels = [v[0] for v in VIEWS]

frames = []


def grab_tiled():
    imgs = []
    for cam in cams:
        renderer.update_scene(sim.data, cam, opt)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 1
        imgs.append(renderer.render().copy())
    if HAVE_CV2:
        for im, lab in zip(imgs, labels):
            cv2.putText(im, lab, (16, 34), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 255), 2, cv2.LINE_AA)
    top = np.hstack([imgs[0], imgs[1]])
    bot = np.hstack([imgs[2], imgs[3]])
    frames.append(np.vstack([top, bot]))


# ---- STAND ----
sim.MAX_CTRL_DELTA = STAND_CTRL_DELTA
hist, stood_for = None, 0
for _ in range(MAX_STAND_STEPS):
    s = stand_single_obs(sim.data)
    hist = np.tile(s, (3, 1)) if hist is None else np.vstack([hist[1:], s])
    a, _ = stand_model.predict(
        vn_stand.normalize_obs(hist.flatten().reshape(1, -1)), deterministic=True)
    sim.step(np.asarray(a).reshape(-1))
    grab_tiled()
    h = sim.data.qpos[2] - getattr(sim, "_support_z", 0.0)
    if h > STAND_GATE_H and -sim._projected_gravity()[2] > 0.9:
        stood_for += 1
        if stood_for >= 5:
            break
    else:
        stood_for = 0

# ---- SETTLE ----
sim.MAX_CTRL_DELTA = WALK_CTRL_DELTA
sim.obs_history = None
sim.cmd_vx = 0.0
for _ in range(SETTLE_STEPS):
    a, _ = walk_model.predict(
        vn_walk.normalize_obs(sim.get_obs().reshape(1, -1)), deterministic=True)
    sim.step(np.asarray(a).reshape(-1))
    grab_tiled()

# ---- WALK ----
sim.cmd_vx = WALK_CMD
for _ in range(WALK_STEPS):
    a, _ = walk_model.predict(
        vn_walk.normalize_obs(sim.get_obs().reshape(1, -1)), deterministic=True)
    _, _, term, _, _ = sim.step(np.asarray(a).reshape(-1))
    grab_tiled()
    if term:
        break

out = f"quad_{TERRAIN}.mp4"
imageio.mimsave(out, frames, fps=FPS, quality=8)
renderer.close()
print(f"wrote {out}  ({len(frames)} frames, 2x2 grid, "
      f"{'labelled' if HAVE_CV2 else 'no labels -- pip install opencv-python for labels'})")
