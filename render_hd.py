"""Render polished HD videos of the sit->stand->walk chain, one MP4 per
terrain. Offscreen 1080p with shadows + a tracking camera -- far better
looking than the live GLFW window, and the right thing for a demo/report.

Requires:  pip install imageio imageio-ffmpeg
Output:    walk_<terrain>.mp4  (in the project folder)
"""
import numpy as np
import mujoco
import imageio

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env import A1StandEnv
from env_walk import A1WalkEnv

# ---- render settings ----
W, H, FPS = 1920, 1080, 50
TERRAINS = ["flat", "slope", "rough", "stairs"]
# DEBUG_VIS=True overlays the MuJoCo debug view -- joint arrows, actuator
# and contact-force arrows -- and writes walk_<terrain>_debug.mp4.
# False gives the clean scene (walk_<terrain>.mp4) -- the standard MuJoCo look.
DEBUG_VIS = False

# ---- chain settings (mirror eval_walk.py) ----
MAX_STAND_STEPS  = 300
WALK_STEPS       = 300
SETTLE_STEPS     = 40
STAND_CTRL_DELTA = 0.02
WALK_CTRL_DELTA  = 0.075
STAND_GATE_H     = 0.31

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


def make_camera():
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = 1          # trunk
    cam.distance = 2.2      # closer = tighter framing
    cam.azimuth = 120       # 90 = pure side, higher = 3/4 hero view
    cam.elevation = -18     # closer to 0 = eye-level, more negative = top-down
    return cam


sim = A1WalkEnv()

for terrain in TERRAINS:
    sim.forced_terrain = terrain
    sim.rsi_prob = 0.0
    sim.max_steps = 10 ** 9
    A1StandEnv.reset(sim)
    sim._prev_foot_xy = np.zeros((4, 2))
    sim._air_time = np.zeros(4)
    sim._stance_time = np.zeros(4)
    sim._prev_contact = set()

    # enlarge the offscreen framebuffer (default 640x480) so HD render fits
    sim.model.vis.global_.offwidth = W
    sim.model.vis.global_.offheight = H
    # renderer + camera + scene options (model is rebuilt per reset)
    renderer = mujoco.Renderer(sim.model, height=H, width=W)
    cam = make_camera()
    opt = mujoco.MjvOption()
    if DEBUG_VIS:
        opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = 1          # joint arrows
        opt.flags[mujoco.mjtVisFlag.mjVIS_ACTUATOR] = 1       # actuators
        opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1   # contact dots
        opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 1   # force arrows
    # nicer look: shadows + reflections on, contact clutter off
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 1
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 1

    frames = []

    def grab():
        renderer.update_scene(sim.data, cam, opt)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 1
        frames.append(renderer.render())

    # ---- STAND ----
    sim.MAX_CTRL_DELTA = STAND_CTRL_DELTA
    hist, stood_for = None, 0
    for _ in range(MAX_STAND_STEPS):
        s = stand_single_obs(sim.data)
        hist = np.tile(s, (3, 1)) if hist is None else np.vstack([hist[1:], s])
        a, _ = stand_model.predict(
            vn_stand.normalize_obs(hist.flatten().reshape(1, -1)),
            deterministic=True)
        sim.step(np.asarray(a).reshape(-1))
        grab()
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
            vn_walk.normalize_obs(sim.get_obs().reshape(1, -1)),
            deterministic=True)
        sim.step(np.asarray(a).reshape(-1))
        grab()

    # ---- WALK ----
    sim.cmd_vx = 0.40
    for _ in range(WALK_STEPS):
        a, _ = walk_model.predict(
            vn_walk.normalize_obs(sim.get_obs().reshape(1, -1)),
            deterministic=True)
        _, _, term, _, _ = sim.step(np.asarray(a).reshape(-1))
        grab()
        if term:
            break

    out = f"walk_{terrain}_debug.mp4" if DEBUG_VIS else f"walk_{terrain}.mp4"
    imageio.mimsave(out, frames, fps=FPS, quality=8)
    renderer.close()
    print(f"wrote {out}  ({len(frames)} frames)")

print("done -- HD videos written for all terrains.")
