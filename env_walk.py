"""A1 velocity-command locomotion, built on the standing env's plant.

Inherits A1StandEnv: same servos, decimation, contacts, support-level
height, terrain loader, domain randomization. Overrides observation
(adds the velocity command), reward (velocity tracking + gait shaping),
and reset (starts STANDING; walking is the task, not standing up).

Terrains: flat, slope, rough. Stairs deliberately excluded in v1.
"""
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

from terrain import TERRAIN_GENERATORS
from env import A1StandEnv


class A1WalkEnv(A1StandEnv):

    # walking needs faster leg swings than standing.
    # 0.075 rad/step (~3.75 rad/s) gives the legs enough authority to
    # drive uphill on slope/rough, where 0.06 left it undershooting.
    MAX_CTRL_DELTA = 0.075

    # Terrain height-scan ("scandots") sample grid, in the base heading
    # frame (metres). Forward-biased because the robot walks forward.
    SCAN_X = np.array([-0.2, 0.0, 0.2, 0.4, 0.6])   # forward offsets
    SCAN_Y = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])  # lateral offsets

    def __init__(self):
        super().__init__()
        self.cmd_vx = 0.0
        # observation gains 3 command dims per stacked frame.
        # VISION (v2): the scandots sensor (height_scan) IS now in the obs --
        # a 5x5 grid of terrain heights around the base lets the policy SEE
        # steps/rocks ahead and climb them. Appended once (current frame),
        # not history-stacked. Requires a fresh train (obs dim changed).
        self.single_obs += 3
        self.n_scan = self.SCAN_X.size * self.SCAN_Y.size   # 25 scandots
        self.scan_noise = 0.005
        # gait-phase clock (sin, cos) appended to the obs so the policy can
        # lock onto a trot rhythm -- the legged_gym / walk-these-ways method.
        self.gait_freq = 1.5                                # trot cadence (Hz)
        self._dphi = 2.0 * np.pi * self.gait_freq * 0.02    # per 0.02 s step
        self._phase0 = 0.0
        self.obs_dim = self.single_obs * self.history_len + 2 + self.n_scan
        self.observation_space = spaces.Box(
            -np.inf, np.inf, (self.obs_dim,), dtype=np.float32)
        self._air_time = np.zeros(4)
        self._vx_body = 0.0

    # ─────────────────────────────────────────────
    # OBSERVATION (adds the command)
    # ─────────────────────────────────────────────
    def get_obs(self):
        grav = self._projected_gravity()
        cmd  = np.array([self.cmd_vx, 0.0, 0.0])
        single = np.concatenate([
            self.data.qpos[7:],
            self.data.qvel[6:],
            grav,
            self.data.qvel[3:6],
            self.data.qvel[0:3],
            cmd,
        ]).astype(np.float32)

        if self.obs_history is None:
            self.obs_history = np.tile(single, (self.history_len, 1))
        else:
            self.obs_history = np.roll(self.obs_history, -1, axis=0)
            self.obs_history[-1] = single
        # gait-phase clock: the policy reads (sin, cos) of the rhythm so it can
        # synchronise its footfalls to a trot. FROZEN at cmd=0 -> no ticking
        # signal to march in place to when told to stand still.
        if abs(self.cmd_vx) > 0.1:
            phi = (self._phase0 + self.step_count * self._dphi) % (2.0 * np.pi)
            phase = np.array([np.sin(phi), np.cos(phi)], dtype=np.float32)
        else:
            phase = np.array([0.0, 1.0], dtype=np.float32)   # frozen (phi=0)
        # scandots: terrain-height grid around the base (vision). Appended
        # once, current frame only. Noisy in training for sim-to-real realism.
        scan = self.height_scan(noise=self.scan_noise)
        return np.concatenate(
            [self.obs_history.flatten(), phase, scan]).astype(np.float32)

    # ─────────────────────────────────────────────
    # TERRAIN HEIGHT SCAN ("scandots") -- exteroception
    # ─────────────────────────────────────────────
    def height_scan(self, noise=0.0):
        """Grid of terrain heights around the base, in the heading frame,
        relative to the ground directly under the base (so ~0 on flat,
        positive over a rock, negative in a dip). Clipped to +-0.3 m.
        Raycasts straight down from above each grid point; the trunk body
        is excluded so the sensor reads terrain, not the robot's own trunk.
        """
        base = self.data.qpos[:3]
        qw, qx, qy, qz = self.data.qpos[3:7]
        yaw = np.arctan2(2.0 * (qw * qz + qx * qy),
                         1.0 - 2.0 * (qy * qy + qz * qz))
        cy, sy = np.cos(yaw), np.sin(yaw)
        ground0 = self._ground_z_below()          # terrain height under base
        vec = np.array([0.0, 0.0, -1.0])
        geomid = np.zeros(1, dtype=np.int32)
        out = np.empty(self.SCAN_X.size * self.SCAN_Y.size, dtype=np.float32)
        k = 0
        for dx in self.SCAN_X:
            for dy in self.SCAN_Y:
                wx = base[0] + cy * dx - sy * dy   # rotate offset by yaw
                wy = base[1] + sy * dx + cy * dy
                pnt = np.array([wx, wy, base[2] + 0.5])
                dist = mujoco.mj_ray(self.model, self.data, pnt, vec,
                                     None, 1, 1, geomid)
                # Accept only hits on the world body (terrain). A ray that
                # misses, or strikes one of the robot's own legs, falls back
                # to the ground level under the base -- otherwise the sensor
                # reads the robot's feet as 0.3 m "rocks".
                if dist >= 0 and self.model.geom_bodyid[geomid[0]] == 0:
                    surf_z = pnt[2] - dist
                else:
                    surf_z = ground0
                out[k] = np.clip(surf_z - ground0, -0.3, 0.3)
                k += 1
        if noise > 0.0:
            out += np.random.uniform(-noise, noise,
                                     size=out.shape).astype(np.float32)
        return out

    # ─────────────────────────────────────────────
    # REWARD (velocity tracking + gait shaping)
    # ─────────────────────────────────────────────
    def compute_reward(self):
        q       = self.data.qpos[7:]
        lin_vel = self.data.qvel[0:3]           # world frame
        ang_vel = self.data.qvel[3:6]           # body frame (free joint)
        grav    = self._projected_gravity()
        upright = -grav[2]
        R       = self.data.xmat[1].reshape(3, 3)
        v_body  = R.T @ lin_vel
        self._vx_body = float(v_body[0])

        # foot contacts + support level (same scheme as standing env)
        feet_in_contact = set()
        for i in range(self.data.ncon):
            c  = self.data.contact[i]
            b1 = self.model.geom_bodyid[c.geom1]
            b2 = self.model.geom_bodyid[c.geom2]
            for fid in self.foot_ids:
                if b1 == fid or b2 == fid:
                    feet_in_contact.add(fid)
        feet_up = len(self.foot_ids) - len(feet_in_contact)
        body_contact = any(
            self.model.geom_bodyid[self.data.contact[i].geom1] == 0
            or self.model.geom_bodyid[self.data.contact[i].geom2] == 0
            for i in range(self.data.ncon))
        grounded = body_contact
        self._grounded = grounded
        self._feet_up = feet_up
        if feet_in_contact:
            zs = [self.data.geom_xpos[self.foot_geom_ids[b]][2]
                  for b in feet_in_contact if b in self.foot_geom_ids]
            if zs:
                self._support_z = float(np.mean(zs)) - 0.02
        h = self.data.qpos[2] - getattr(self, "_support_z", 0.0)

        # gait shaping (only when commanded to move):
        # touchdown after a real swing (>0.25 s) earns; after a
        # shuffle-lift it LOSES. Shuffling is no longer a safe optimum.
        moving = abs(self.cmd_vx) > 0.1
        touchdown_r = 0.0
        for i, fid in enumerate(self.foot_ids):
            if fid in feet_in_contact:
                if self._air_time[i] > 0.0:
                    touchdown_r += float(
                        np.clip(self._air_time[i], 0.0, 0.40) - 0.25)
                self._air_time[i] = 0.0
                self._stance_time[i] += 0.02      # how long this foot has been down
            else:
                self._air_time[i] += 0.02
                self._stance_time[i] = 0.0

        # foot slip: a foot in contact must not drag horizontally
        slip = 0.0
        prev_contact = getattr(self, "_prev_contact", set())
        for i, fid in enumerate(self.foot_ids):
            g = self.foot_geom_ids.get(fid)
            if g is None:
                continue
            xy = self.data.geom_xpos[g][:2].copy()
            if fid in feet_in_contact and fid in prev_contact:
                slip += float(np.linalg.norm(xy - self._prev_foot_xy[i]))
            self._prev_foot_xy[i] = xy
        self._prev_contact = set(feet_in_contact)

        # ── rewards ──
        track_r   = 8.0 * np.exp(-12.0 * (v_body[0] - self.cmd_vx) ** 2)
        # refusing to move when commanded is priced -- middle ground: enough to
        # cure the flat startup-march, gentle enough that a foot caught on
        # rough/stairs can stall safely instead of lurching into a fall.
        stall_pen = 2.0 if (moving and abs(v_body[0]) < 0.05) else 0.0
        upright_r = 3.0 * np.clip(upright, 0.0, 1.0) * (1.0 if grounded else 0.0)
        height_r  = (3.0 * np.exp(-40.0 * (h - self.TARGET_HEIGHT) ** 2)
                     if grounded else 0.0)
        air_r     = 12.0 * touchdown_r if moving else 0.0
        slip_pen  = 120.0 * slip
        # stand-still: at cmd=0, reward keeping all feet planted (kills the
        # march-in-place). Only active when NOT moving -> trot untouched.
        stand_still_r = 1.5 if (not moving and feet_up == 0) else 0.0

        # ── phase-clock trot reward (legged_gym / walk-these-ways style) ──
        # The rhythm clock says which feet SHOULD be in stance vs swing right
        # now: diagonal FR+RL in stance for the first half of the cycle, FL+RR
        # for the second half. Reward each foot for matching. This gives
        # training an unambiguous symmetric-trot target and breaks the lopsided
        # kickstand that contact penalties could not. foot_ids = [FR,FL,RR,RL].
        phi = (self._phase0 + self.step_count * self._dphi) % (2.0 * np.pi)
        first_half = phi < np.pi
        want = (first_half, not first_half, not first_half, first_half)
        gait_match = 0.0
        for i, fid in enumerate(self.foot_ids):
            c = 1.0 if fid in feet_in_contact else 0.0
            gait_match += 1.0 - abs(c - (1.0 if want[i] else 0.0))
        gait_r = (gait_match - 2.0) if moving else 0.0   # +2 perfect, -2 worst

        # ── penalties ──
        # heading-hold: penalise accumulated yaw (deviation from straight).
        # yaw_pen below damps turning RATE; this corrects the drifted heading
        # itself, which is what makes the path slant right. cmd is pure
        # forward, so straight = yaw 0.
        qw, qx, qy, qz = self.data.qpos[3:7]
        yaw = np.arctan2(2.0 * (qw * qz + qx * qy),
                         1.0 - 2.0 * (qy * qy + qz * qz))
        heading_pen     = 2.0 * yaw ** 2
        lat_pen         = 3.0 * v_body[1] ** 2
        z_vel_pen       = 1.5 * lin_vel[2] ** 2
        yaw_pen         = 1.0 * ang_vel[2] ** 2
        rate_pen        = 0.5 * (ang_vel[0] ** 2 + ang_vel[1] ** 2)
        tilt_pen        = 4.0 * (grav[0] ** 2 + grav[1] ** 2)
        ctrl_delta      = (self.data.ctrl - self.prev_ctrl) / self.ACTION_SCALE
        # 1.0: 3.0 over-damped the legs -- slope tracking regressed
        # 0.046 -> 0.100 without actually looking smoother, proving
        # action-rate is the wrong lever for gait naturalness. Back to the
        # stand env's proven 1.0; combined with MAX_CTRL_DELTA=0.075 the
        # legs now have MORE swing authority than the 0.046 baseline, which
        # is the "more power on slope/rough". Smoothness comes from a gait
        # term (trot symmetry) that doesn't fight power.
        action_rate_pen = 1.0 * float(np.sum(ctrl_delta ** 2))
        airborne_pen    = {4: 5.0, 3: 1.0}.get(feet_up, 0.0)  # trot has 2 up
        pose_pen        = 0.05 * float(np.sum((q - self.default_pose) ** 2))

        self.prev_ctrl = self.data.ctrl.copy()

        reward = (
            track_r + upright_r + height_r + air_r + 2.0 * gait_r
            + stand_still_r
            - lat_pen - z_vel_pen - yaw_pen - rate_pen - tilt_pen
            - action_rate_pen - airborne_pen - pose_pen - slip_pen
            - stall_pen - heading_pen
        )
        return float(reward)

    # ─────────────────────────────────────────────
    # RESET (standing spawn + velocity command)
    # ─────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        self.total_resets += 1

        names = ["flat", "slope", "rough", "stairs"]
        # stairs added for v2. Flat kept highest so the trot doesn't drift;
        # stairs at 0.25 is enough to learn the climb.
        self.current_terrain = (self.forced_terrain
                                or np.random.choice(names, p=[0.35, 0.20, 0.20, 0.25]))
        self._load_terrain(TERRAIN_GENERATORS[self.current_terrain]())
        dt = self.model.opt.timestep
        ctrl_dt = dt * self.decimation
        self._airborne_limit = max(2, int(0.06 / ctrl_dt))
        self._airborne_grace = max(3, int(0.10 / ctrl_dt))
        self._dphi   = 2.0 * np.pi * self.gait_freq * ctrl_dt
        self._phase0 = np.random.uniform(0.0, 2.0 * np.pi)   # random start phase

        self.step_count      = 0
        self._airborne_steps = 0
        self.time_to_stand   = None
        self.stood           = False
        self.obs_history     = None
        self._prev_lin_vel   = np.zeros(3)
        self._air_time       = np.zeros(4)
        self._stance_time    = np.zeros(4)
        self._prev_foot_xy   = np.zeros((4, 2))
        self._prev_contact   = set()

        mujoco.mj_resetData(self.model, self.data)

        # standing spawn (feet just above local surface, settle handles rest)
        surf_lift = 0.06 if self.current_terrain == "rough" else 0.04
        self.data.qpos[0]   = np.random.uniform(-0.05, 0.05)
        self.data.qpos[1]   = np.random.uniform(-0.05, 0.05)
        self.data.qpos[2]   = self.TARGET_HEIGHT + surf_lift
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[7:]  = (self.default_pose
                               + 0.03 * np.random.randn(self.act_dim))
        self.data.qvel[:]   = 0.0

        # domain randomization (same as standing)
        self.model.body_mass[:]     = self.default_mass * np.random.uniform(0.90, 1.10)
        self.model.geom_friction[:] = self.default_friction * np.random.uniform(0.80, 1.20)
        self.actuator_noise         = np.random.uniform(0.97, 1.03, size=self.act_dim)

        self.prev_action = np.zeros(self.act_dim)
        self.prev_ctrl = np.clip(
            self.data.qpos[7:].copy(),
            self.model.actuator_ctrlrange[:, 0],
            self.model.actuator_ctrlrange[:, 1])

        # settle onto the feet, then start at rest
        self.data.ctrl[:] = self.prev_ctrl
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)
        self.data.qvel[:] = 0.0
        self._support_z = self._ground_z_below()

        # velocity command: mostly forward, sometimes "stand still".
        # Minimum 0.25: the ultra-slow regime is the hardest gait and
        # not worth fighting for in v1.
        self.cmd_vx = (0.0 if np.random.rand() < 0.10
                       else np.random.uniform(0.25, 0.55))

        mujoco.mj_forward(self.model, self.data)
        return self.get_obs(), {}
