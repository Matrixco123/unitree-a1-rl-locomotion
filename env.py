import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
from terrain import TERRAIN_GENERATORS
import tempfile
import os
import re


class A1StandEnv(gym.Env):

    ACTION_SCALE = 0.6
    MAX_CTRL_DELTA = 0.02   # rad per control step (50 Hz) -> 1.0 rad/s max

    def __init__(self):
        super().__init__()

        self.base_xml = (
            "D:/mujoco_menagerie-main/"
            "mujoco_menagerie-main/unitree_a1/scene.xml"
        )
        self.forced_terrain = None
        self.rsi_prob = 0.5
        self.decimation = 10
        self.kp = 10.0
        self.kd = 3.0
        self.total_resets    = 0

        self.model = mujoco.MjModel.from_xml_path(self.base_xml)
        self.data  = mujoco.MjData(self.model)

        self.act_dim  = self.model.nu
        self.foot_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ["FR_calf", "FL_calf", "RR_calf", "RL_calf"]
        ]
        assert all(fid != -1 for fid in self.foot_ids), \
            f"Foot body lookup failed: {self.foot_ids}"

        self.single_obs  = (self.model.nq - 7) + (self.model.nv - 6) + 3 + 3 + 3
        self.history_len = 3
        self.obs_dim     = self.single_obs * self.history_len

        self.observation_space = spaces.Box(
            -np.inf, np.inf, (self.obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(-1.0, 1.0, (self.act_dim,), dtype=np.float32)

        self.step_count = 0
        self.max_steps  = 300

        self.default_mass     = self.model.body_mass.copy()
        self.default_friction = self.model.geom_friction.copy()
        self.actuator_noise   = np.ones(self.act_dim)

        self.prev_action   = np.zeros(self.act_dim)
        self.prev_ctrl     = np.zeros(self.act_dim)
        self._prev_lin_vel = np.zeros(3)
        self.obs_history   = None

        self.time_to_stand = None
        self.stood         = False

        self.default_pose = np.array([
            0.0,  0.67, -1.3,
            0.0,  0.67, -1.3,
            0.0,  0.67, -1.3,
            0.0,  0.67, -1.3,
        ])
        self.sitting_pose = np.array([
            0.0,  1.4, -2.6,
            0.0,  1.4, -2.6,
            0.0,  1.4, -2.6,
            0.0,  1.4, -2.6,
        ])

        self.sitting_action = np.clip(
            (self.sitting_pose - self.default_pose) / self.ACTION_SCALE,
            -1.0, 1.0
        )
        self._sit2stand_abs = np.abs(self.default_pose - self.sitting_pose)

        self.TARGET_HEIGHT = 0.32
        self.CALF_CROUCH   = -1.8

        self.calf_indices = self._find_calf_indices(self.model)

        self._fr = slice(0, 3)
        self._fl = slice(3, 6)
        self._rr = slice(6, 9)
        self._rl = slice(9, 12)

    # ─────────────────────────────────────────────
    # STATIC HELPERS
    # ─────────────────────────────────────────────
    @staticmethod
    def _find_calf_indices(model):
        indices = []
        for i in range(model.njnt):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
            if any(k in name.lower() for k in ("calf", "knee", "lower")):
                idx = i - 1
                if 0 <= idx < model.nu:
                    indices.append(idx)
        if len(indices) != 4:
            print("=== JOINT NAME DEBUG ===")
            for i in range(model.njnt):
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
                print(f"  joint {i:2d} (actuated idx {i-1:2d}): {name}")
            print("Falling back to [2, 5, 8, 11]")
            indices = [2, 5, 8, 11]
        return sorted(indices)

    @staticmethod
    def _find_foot_ids(model):
        foot_names = ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]
        ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in foot_names]
        ids = [i for i in ids if i >= 0]
        if len(ids) < 4:
            ids = [i for i in range(model.nbody) if "foot" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or "").lower()]
        if len(ids) < 4:
            ids = list(range(model.nbody - 4, model.nbody))
        return ids[:4]

    # ─────────────────────────────────────────────
    # TERRAIN
    # ─────────────────────────────────────────────
    def _load_terrain(self, terrain_xml):
        with open(self.base_xml, 'r') as f:
            xml = f.read()
        xml = re.sub(r'<geom[^>]*name="floor"[^>]*/>', '', xml)
        mat_lines  = re.findall(r'<(?:material|texture)\b[^/]*/>', terrain_xml)
        geom_block = re.sub(r'<(?:material|texture)\b[^/]*/>\s*', '', terrain_xml)
        if '</asset>' in xml:
            xml = xml.replace('</asset>', '\n'.join(mat_lines) + '\n</asset>')
        xml = xml.replace('</worldbody>', geom_block + '\n</worldbody>')

        tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.xml', delete=False)
        tmp.write(xml); tmp.close()

        base_dir = os.path.dirname(self.base_xml)
        assets = {}
        for root, _, files in os.walk(base_dir):
            for f in files:
                path = os.path.join(root, f)
                rel  = os.path.relpath(path, base_dir).replace("\\", "/")
                with open(path, "rb") as fh:
                    assets[rel] = fh.read()

        self.model = mujoco.MjModel.from_xml_path(tmp.name, assets=assets)
        self.data  = mujoco.MjData(self.model)
        os.unlink(tmp.name)
        self.default_mass     = self.model.body_mass.copy()
        self.default_friction = self.model.geom_friction.copy()
        self.foot_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ["FR_calf", "FL_calf", "RR_calf", "RL_calf"]
        ]
        assert all(fid != -1 for fid in self.foot_ids), \
            f"Foot body lookup failed: {self.foot_ids}"
        self.calf_indices     = self._find_calf_indices(self.model)
        # foot sphere geoms (for support-level height measurement)
        self.foot_geom_ids = {}
        for g in range(self.model.ngeom):
            b = self.model.geom_bodyid[g]
            if (b in self.foot_ids
                    and self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE):
                self.foot_geom_ids[b] = g

    # ─────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────
    def _projected_gravity(self):
        R = self.data.xmat[1].reshape(3, 3)
        return R.T @ np.array([0.0, 0.0, -1.0])

    def _ground_z_below(self):
        """World z of the terrain surface directly under the trunk
        (downward raycast, trunk body excluded). Makes height
        measurements terrain-relative on stairs/slope/rough."""
        pnt = np.array([self.data.qpos[0], self.data.qpos[1],
                        self.data.qpos[2]], dtype=np.float64)
        vec = np.array([0.0, 0.0, -1.0])
        geomid = np.zeros(1, dtype=np.int32)
        dist = mujoco.mj_ray(self.model, self.data, pnt, vec,
                             None, 1, 1, geomid)
        if dist < 0:          # no hit below (shouldn't happen)
            return 0.0
        return float(pnt[2] - dist)

    

    # ─────────────────────────────────────────────
    # OBSERVATION
    # ─────────────────────────────────────────────
    def get_obs(self):
        grav   = self._projected_gravity()
        single = np.concatenate([
            self.data.qpos[7:],
            self.data.qvel[6:],
            grav,
            self.data.qvel[3:6],
            self.data.qvel[0:3],
        ]).astype(np.float32)

        if self.obs_history is None:
            self.obs_history = np.tile(single, (self.history_len, 1))
        else:
            self.obs_history = np.roll(self.obs_history, -1, axis=0)
            self.obs_history[-1] = single
        return self.obs_history.flatten()

    # ─────────────────────────────────────────────
    # REWARD
    # ─────────────────────────────────────────────
    def compute_reward(self):
        h        = self.data.qpos[2] - getattr(self, "_support_z", 0.0)
        q        = self.data.qpos[7:]
        lin_vel  = self.data.qvel[0:3]
        ang_vel  = self.data.qvel[3:6]
        grav     = self._projected_gravity()
        upright  = -grav[2]
        # Foot contact computation
        feet_in_contact = set()
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1 = self.model.geom_bodyid[c.geom1]
            b2 = self.model.geom_bodyid[c.geom2]
            for fid in self.foot_ids:
                if b1 == fid or b2 == fid:
                    feet_in_contact.add(fid)
        feet_up = len(self.foot_ids) - len(feet_in_contact)
        # Support level = mean height of feet currently in contact.
        # Only updates while grounded (stale in flight), so lifting the
        # feet cannot inflate the height measurement.
        if feet_in_contact:
            zs = [self.data.geom_xpos[self.foot_geom_ids[b]][2]
                  for b in feet_in_contact if b in self.foot_geom_ids]
            if zs:
                self._support_z = float(np.mean(zs)) - 0.02
                h = self.data.qpos[2] - self._support_z
        body_contact = any(
            self.model.geom_bodyid[self.data.contact[i].geom1] == 0
            or self.model.geom_bodyid[self.data.contact[i].geom2] == 0
            for i in range(self.data.ncon)
        )
        grounded = body_contact
        self._grounded = grounded
        self._feet_up = feet_up
        ctrl_delta = (self.data.ctrl - self.prev_ctrl) / self.ACTION_SCALE
        action_rate_pen = 1.0 * float(np.sum(ctrl_delta ** 2))

        # ── 1. UPRIGHT ─────────────────────────────────────────────
        upright_r = 6.0 * np.clip(upright, 0.0, 1.0) * (1.0 if grounded else 0.0)

        # ── 2. HEIGHT — gated on foot contact ──────────────────────
        # ── 2. HEIGHT — gated on foot contact AND low vertical speed ──
        vz_gate = np.exp(-4.0 * lin_vel[2] ** 2)   # ~0 during a launch, ~1 at rest
        if grounded:
            err      = h - self.TARGET_HEIGHT
            base_h_r = (5.0 * np.exp(-30.0  * err ** 2) if err <= 0
                        else 5.0 * np.exp(-200.0 * err ** 2))
            height_r = base_h_r * vz_gate
        else:
            height_r = -5.0 * np.clip(h - 0.08, 0.0, 0.6)

        # ── 3. JOINT PROGRESS ──────────────────────────────────────
        progress_per_joint = np.clip(
            (q - self.sitting_pose) / (self._sit2stand_abs + 1e-6), 0.0, 1.0
        )
        progress_r = 4.0 * float(np.mean(progress_per_joint)) if grounded else 0.0

        
        

        # ── 5. REAR CALF EXTENSION BONUS ───────────────────────────
        # calf_indices sorted = [2,5,8,11]; [2],[3] = RR(8), RL(11)
        
        # ── 6. STILLNESS BONUS ─────────────────────────────────────
        xy_speed    = float(np.hypot(lin_vel[0], lin_vel[1]))
        still_bonus = (3.0 * np.exp(-5.0 * xy_speed)
                       if (h > 0.26 and upright > 0.88 and feet_up == 0)
                       else 0.0)

        # ── 7. TILT PENALTY ────────────────────────────────────────
        tilt_pen = 8.0 * (grav[0] ** 2 + grav[1] ** 2)

        # ── 8. AIRBORNE PENALTY ────────────────────────────────────
        airborne_pen = {4: 15.0, 3: 6.0, 2: 2.0}.get(feet_up, 0.0)

        # ── 9. CALF PENALTY — per-leg + asymmetry detector ─────────
        calf_angles  = q[self.calf_indices]
        calf_deficit = np.clip(self.CALF_CROUCH - calf_angles, 0.0, None)
        calf_pen     = 3.0 * float(np.sum(calf_deficit ** 2))
        if h > 0.15 and np.any(calf_deficit > 0):
            calf_pen += 3.0 * float(np.var(calf_deficit))

        
        # ── 10. Z-VELOCITY PENALTY ──────────────────────────────────
        z_vel_pen = 5.0 * lin_vel[2] ** 2

        
        # ── 11. ROLL-RATE PENALTY ──────────────────────────────────
        # ── 11. ROLL/PITCH-RATE PENALTY ─────────────────────────────
        roll_rate_pen  = 2.0 * ang_vel[0] ** 2
        pitch_rate_pen = 4.0 * ang_vel[1] ** 2

        # ── 12. POSE REGULARISATION ────────────────────────────────
        pose_pen = 0.03 * float(np.sum((q - self.default_pose) ** 2))

        # ── 13. HORIZONTAL DRIFT PENALTY ───────────────────────────
        xy_vel_pen = 5.0 * float(lin_vel[0] ** 2 + lin_vel[1] ** 2)
        
        

        self.prev_ctrl     = self.data.ctrl.copy()
        self._prev_lin_vel = lin_vel.copy()
        

        reward = (
            upright_r
            + height_r
            + progress_r
           
            + still_bonus
            - tilt_pen
            - action_rate_pen
            - airborne_pen
            - calf_pen
            - z_vel_pen
            - roll_rate_pen
            - pitch_rate_pen
            - pose_pen
            - xy_vel_pen
        )
        return float(reward)

    # ─────────────────────────────────────────────
    # STEP
    # ─────────────────────────────────────────────
    def step(self, action):
        self.step_count += 1

        action = np.clip(action, -1.0, 1.0)
        action = 0.8 * self.prev_action + 0.2 * action
        self.prev_action = action

        target = self.default_pose + action * self.ACTION_SCALE * self.actuator_noise
        # Actuators are position servos (kp=100): ctrl IS the target angle.
        target = np.clip(target,
                         self.model.actuator_ctrlrange[:, 0],
                         self.model.actuator_ctrlrange[:, 1])
        # Rate limiter: the commanded target may move at most MAX_CTRL_DELTA
        # per control step. Forces a pressed, smooth rise -- a hop can no
        # longer be commanded. Steady-state control is unaffected.
        ctrl = self.prev_ctrl + np.clip(target - self.prev_ctrl,
                                        -self.MAX_CTRL_DELTA,
                                        self.MAX_CTRL_DELTA)
        self.data.ctrl[:] = ctrl
        for _ in range(self.decimation):
            mujoco.mj_step(self.model, self.data)

        obs    = self.get_obs()
        reward = self.compute_reward()

        h       = self.data.qpos[2] - getattr(self, "_support_z", 0.0)
        grav    = self._projected_gravity()
        upright = -grav[2]

        any_ground_contact = False
        for i in range(self.data.ncon):
            c  = self.data.contact[i]
            b1 = self.model.geom_bodyid[c.geom1]
            b2 = self.model.geom_bodyid[c.geom2]
            if b1 == 0 or b2 == 0:          # one side is the world body
                any_ground_contact = True
                break

        if self.step_count > self._airborne_grace and not any_ground_contact:
            self._airborne_steps += 1
        else:
            self._airborne_steps = 0

        term_reason = None
        if   h < 0.03:                  term_reason = "h_low"
        elif h > 1.0:                  term_reason = "h_high"
        elif upright < 0.40:            term_reason = "upright"
        elif abs(grav[0]) > 0.92:       term_reason = "tilt_x"
        elif abs(grav[1]) > 0.92:       term_reason = "tilt_y"
        terminated = term_reason is not None
        if terminated:
            reward -= 20.0
        truncated = bool(self.step_count >= self.max_steps)

        if (not self.stood and h > 0.24 and upright > 0.88
                and getattr(self, "_grounded", False)):
            self.stood = True
            self.time_to_stand = self.step_count

        final_success = (
            truncated
            and h > 0.24
            and upright > 0.88
        )

        info = {
            "stood":         final_success,
            "time_to_stand": self.time_to_stand,
            "final_height":  h,
            "final_upright": upright,
            "terrain":       self.current_terrain,
            "term_reason":   term_reason,
            "term_step":     self.step_count,
            "final_x":       float(self.data.qpos[0]),
            "final_y":       float(self.data.qpos[1]),
        }
        return obs, reward, terminated, truncated, info

    # ─────────────────────────────────────────────
    # RESET
    # ─────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.total_resets += 1

        r = self.total_resets
        if   r < 40:  weights = [0.65, 0.25, 0.10, 0.00]
        elif r < 120: weights = [0.40, 0.25, 0.20, 0.15]
        else:         weights = [0.25, 0.25, 0.25, 0.25]
        terrain_names        = ["flat", "slope", "stairs", "rough"]
        self.current_terrain = self.forced_terrain or np.random.choice(terrain_names, p=weights)
        self._load_terrain(TERRAIN_GENERATORS[self.current_terrain]())
        dt = self.model.opt.timestep
        ctrl_dt = dt * self.decimation
        self._airborne_limit = max(2, int(0.06 / ctrl_dt))
        self._airborne_grace = max(3, int(0.10 / ctrl_dt))

        self.step_count    = 0
        self._airborne_steps = 0
        self.time_to_stand = None
        self.stood         = False
        self.obs_history   = None
        self.prev_ctrl     = np.zeros(self.act_dim)
        self._prev_lin_vel = np.zeros(3)

        if self.total_resets == 1:
            print(f"[ENV] Calf joint indices: {self.calf_indices}")

        mujoco.mj_resetData(self.model, self.data)

        if   self.current_terrain == "stairs":
            self.data.qpos[2] = np.random.uniform(0.13, 0.17)
            self.data.qpos[0] = np.random.uniform(-0.06, 0.06)
        elif self.current_terrain == "slope":
            self.data.qpos[2] = np.random.uniform(0.06, 0.11)
        elif self.current_terrain == "rough":
            # start higher so the folded legs don't begin inside the terrain
            # (near-spawn mounds are now flatter, but keep clearance)
            self.data.qpos[2] = np.random.uniform(0.13, 0.17)
        else:
            self.data.qpos[2] = np.random.uniform(0.05, 0.09)

        interp    = np.random.uniform(0.0, 0.2)
        base_pose = (1 - interp) * self.sitting_pose + interp * self.default_pose
        self.data.qpos[7:] = base_pose + 0.03 * np.random.randn(self.act_dim)

        max_angle = 0.05 if self.current_terrain == "slope" else 0.20
        angle = np.random.uniform(-max_angle, max_angle)
        axis  = np.random.randn(3); axis /= np.linalg.norm(axis) + 1e-8
        self.data.qpos[3:7] = [np.cos(angle / 2), *(np.sin(angle / 2) * axis)]

        self.data.qvel[0:3] = np.random.uniform(-0.10, 0.10, 3)
        self.data.qvel[3:6] = np.random.uniform(-0.10, 0.10, 3)

        self.model.body_mass[:]     = self.default_mass     * np.random.uniform(0.90, 1.10)
        self.model.geom_friction[:] = self.default_friction * np.random.uniform(0.80, 1.20)
        self.actuator_noise         = np.random.uniform(0.97, 1.03, size=self.act_dim)

        noise = 0.05 * np.random.randn(self.act_dim)
        self.prev_action = np.clip(self.sitting_action + noise, -1.0, 1.0)
        
        
        # RSI: start some flat episodes partway or fully risen
        if self.current_terrain == "flat" and np.random.rand() < self.rsi_prob:
            alpha = np.random.uniform(0.3, 1.0)
            q_blend = self.sitting_pose + alpha * (self.default_pose - self.sitting_pose)
            self.data.qpos[7:]  = q_blend + np.random.uniform(
                -0.05, 0.05, size=self.default_pose.shape)
            self.data.qpos[2]   = 0.09 + alpha * (self.TARGET_HEIGHT - 0.09) \
                                  + np.random.uniform(0.005, 0.02)
            self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[:]   = 0.0
            self.prev_action    = np.zeros(self.act_dim)
            

        # Hold the ACTUAL spawn pose during settle. The servo ctrlrange can
        # represent a full sit even though the action space (default +/- 0.6)
        # cannot. Seeding prev_ctrl at the sit makes the rate limiter walk
        # the command from true sitting toward the policy's targets at
        # MAX_CTRL_DELTA/step -> a visible, paced stand-up.
        self.prev_ctrl = np.clip(
            self.data.qpos[7:].copy(),
            self.model.actuator_ctrlrange[:, 0],
            self.model.actuator_ctrlrange[:, 1])

        # Settle: 0.2 s of physics so the episode starts grounded,
        # penetration-free, and at rest.
        self.data.ctrl[:] = self.prev_ctrl
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)
        self.data.qvel[:] = 0.0
        # initialize support level (raycast fallback until feet touch)
        self._support_z = self._ground_z_below()

        mujoco.mj_forward(self.model, self.data)
        return self.get_obs(), {}



