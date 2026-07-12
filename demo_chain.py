"""Sit -> Stand -> Walk, chained in a single continuous simulation.

Phase 1 drives the plant with the STAND policy (a1_stand) from the folded
sitting spawn until the robot is upright. Control then hands off, in the
SAME sim (same MuJoCo model+data, so the viewer never cuts), to the WALK
policy (a1_walk) with a forward velocity command.

The two policies have different observation sizes (walk appends the 3-dim
command) and their own VecNormalize stats, but they share the identical
plant and step()/servo path -- so we run one sim and just feed each policy
the observation it expects, normalized by its own stats.

Set HEADLESS=True to run without the viewer (prints phase/height only) for
a quick correctness check.
"""
import time
import numpy as np
import mujoco
import mujoco.viewer

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env import A1StandEnv
from env_walk import A1WalkEnv

# ── config ──────────────────────────────────────────────────────────────
HEADLESS       = False        # True = no viewer, just print phase + height
TERRAINS       = ["flat", "slope", "rough"]
WALK_CMD       = 0.40         # forward velocity command (m/s) for the walk phase
MAX_STAND_STEPS = 150         # safety cap on the stand-up phase
WALK_STEPS      = 400         # length of the walk phase per episode
STAND_CTRL_DELTA = 0.02       # rate limit during stand-up (a1_stand trained at 0.02;
                              # walk's 0.075 made the rise too fast). Lower = slower rise.
WALK_CTRL_DELTA  = 0.075      # rate limit for the walk phase
SETTLE_STEPS     = 20         # walk policy settles at cmd=0 after hand-off (kills jerk)
PLAYBACK_SPEED  = 1.0
CTRL_DT         = 0.02        # one policy step = 20 ms sim time

# ── load both policies + their normalization stats ──────────────────────
stand_model = PPO.load("a1_stand")
walk_model  = PPO.load("a1_walk")

# VecNormalize objects are used ONLY to normalize observations with each
# policy's training-time running stats. The dummy envs supply the right
# observation shapes; we never step them.
vn_stand = VecNormalize.load("a1_vecnorm.pkl", DummyVecEnv([lambda: A1StandEnv()]))
vn_stand.training = False
vn_walk = VecNormalize.load("a1_walk_vecnorm.pkl", DummyVecEnv([lambda: A1WalkEnv()]))
vn_walk.training = False


def stand_single_obs(data):
    """The 33-dim per-frame STAND observation, read from shared sim data
    (mirrors A1StandEnv.get_obs exactly, minus the history stacking)."""
    R = data.xmat[1].reshape(3, 3)
    grav = R.T @ np.array([0.0, 0.0, -1.0])
    return np.concatenate([
        data.qpos[7:],
        data.qvel[6:],
        grav,
        data.qvel[3:6],
        data.qvel[0:3],
    ]).astype(np.float32)


def _sync(viewer):
    step_start = time.perf_counter()
    viewer.sync()
    elapsed = time.perf_counter() - step_start
    time.sleep(max(0.0, CTRL_DT / PLAYBACK_SPEED - elapsed))


def main():
    sim = A1WalkEnv()
    for terrain in TERRAINS:
        # reset once (outside the viewer) so sim.model/data exist for this
        # terrain, then attach the viewer to the fresh data.
        sim.forced_terrain = terrain
        sim.rsi_prob = 0.0
        sim.max_steps = 10 ** 9
        A1StandEnv.reset(sim)
        # We spawned via the STAND reset, so the walk-reward bookkeeping that
        # A1WalkEnv.reset normally sets up doesn't exist yet. Seed it before
        # any sim.step (which computes the walk reward internally).
        sim._prev_foot_xy = np.zeros((4, 2))
        sim._air_time     = np.zeros(4)
        sim._stance_time  = np.zeros(4)
        sim._prev_contact = set()
        if HEADLESS:
            _run_after_reset(sim, terrain, viewer=None)
        else:
            with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = 1
                viewer.cam.distance = 2.5
                viewer.cam.azimuth = 90
                viewer.cam.elevation = -20
                _run_after_reset(sim, terrain, viewer)


def _run_after_reset(sim, terrain, viewer):
    """Phases run on the already-reset sim (avoids a double reset that would
    rebuild model/data and detach the viewer)."""
    # Phase 1
    sim.MAX_CTRL_DELTA = STAND_CTRL_DELTA   # pace the rise as trained
    stand_hist = None
    stood_for = 0
    for _ in range(MAX_STAND_STEPS):
        single = stand_single_obs(sim.data)
        stand_hist = (np.tile(single, (3, 1)) if stand_hist is None
                      else np.vstack([stand_hist[1:], single]))
        obs_n = vn_stand.normalize_obs(stand_hist.flatten().reshape(1, -1))
        action, _ = stand_model.predict(obs_n, deterministic=True)
        sim.step(np.asarray(action).reshape(-1))
        if viewer is not None:
            _sync(viewer)
        h = sim.data.qpos[2] - getattr(sim, "_support_z", 0.0)
        # hand off only once FULLY stood (~0.32); 0.26 handed off crouched and
        # the walker couldn't lift a foot on rough. Let it finish rising.
        if h > 0.30 and -sim._projected_gravity()[2] > 0.9:
            stood_for += 1
            if stood_for >= 5:
                break
        else:
            stood_for = 0
    print(f"[{terrain:6s}] stood after {sim.step_count} steps "
          f"(h={sim.data.qpos[2]-getattr(sim,'_support_z',0.0):.3f}) "
          f"-> WALK cmd={WALK_CMD:+.2f}")

    # Transition: settle into the walk stance at cmd=0 before moving (kills the
    # stand->walk jerk that bends the path), then command forward.
    sim.MAX_CTRL_DELTA = WALK_CTRL_DELTA
    sim.obs_history = None
    sim.cmd_vx = 0.0
    for _ in range(SETTLE_STEPS):
        obs_n = vn_walk.normalize_obs(sim.get_obs().reshape(1, -1))
        action, _ = walk_model.predict(obs_n, deterministic=True)
        sim.step(np.asarray(action).reshape(-1))
        if viewer is not None:
            _sync(viewer)
    sim.cmd_vx = WALK_CMD

    # Phase 2: walk
    for _ in range(WALK_STEPS):
        obs_n = vn_walk.normalize_obs(sim.get_obs().reshape(1, -1))
        action, _ = walk_model.predict(obs_n, deterministic=True)
        _, _, terminated, _, _ = sim.step(np.asarray(action).reshape(-1))
        if viewer is not None:
            _sync(viewer)
        if terminated:
            print(f"[{terrain:6s}] fell during walk at step {sim.step_count}")
            return
    print(f"[{terrain:6s}] walked ok | final vx={sim._vx_body:+.2f} "
          f"x={sim.data.qpos[0]:+.2f}")


if __name__ == "__main__":
    main()
