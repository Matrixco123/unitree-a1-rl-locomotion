"""Warm-start the new 110-input phase-clock walk policy FROM the current
108-input walker, so we don't restart training from scratch.

It copies every trained weight; the two new phase-clock inputs get ZERO
first-layer weights, so the warm-started policy initially IGNORES the clock and
walks exactly as before -- then learns to use the rhythm during the continuation
in train_walk.py. It also expands the VecNormalize obs stats 108 -> 110.

Run ONCE, after the env_walk phase-clock edits, BEFORE train_walk.py:
    python warm_start.py
Prereqs: a1_walk.zip and a1_walk_vecnorm.pkl are the current 108-dim walker.
(They're also backed up as a1_walk_blind.* if you need to start over.)
"""
import pickle
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from env_walk import A1WalkEnv

MODEL = "a1_walk"
VN    = "a1_walk_vecnorm.pkl"

# 1) load the old 108-dim policy
old = PPO.load(MODEL)
old_sd = old.policy.state_dict()
old_obs = old.observation_space.shape[0]
print(f"old policy obs dim: {old_obs}")

# 2) fresh model with the NEW (110-dim) env, identical architecture
env = DummyVecEnv([lambda: A1WalkEnv()])
new_obs = env.observation_space.shape[0]
print(f"new env obs dim:    {new_obs}")
new = PPO("MlpPolicy", env,
          policy_kwargs=dict(net_arch=[256, 256], log_std_init=-1.0))
new_sd = new.policy.state_dict()

# 3) copy weights; the only shape mismatch is each first Linear layer's weight
#    ([256, 110] vs [256, 108]) -- copy the old columns, zero the 2 new ones.
for k in new_sd:
    if k not in old_sd:
        print(f"  (skip, new-only) {k}")
        continue
    if new_sd[k].shape == old_sd[k].shape:
        new_sd[k] = old_sd[k].clone()
    else:
        w = new_sd[k].clone()
        n = old_sd[k].shape[1]
        w[:, :n] = old_sd[k]
        w[:, n:] = 0.0
        new_sd[k] = w
        print(f"  expanded {k}: {tuple(old_sd[k].shape)} -> {tuple(w.shape)}")
new.policy.load_state_dict(new_sd)
new.save(MODEL)
print(f"saved warm-started policy -> {MODEL}.zip")

# 4) expand the VecNormalize obs statistics 108 -> 110.
#    Read the old stats straight from the pickle -- VecNormalize.load refuses
#    to attach 108-dim stats to a 110-dim env.
with open(VN, "rb") as f:
    old_vn = pickle.load(f)
old_mean  = np.asarray(old_vn.obs_rms.mean, dtype=np.float64)
old_var   = np.asarray(old_vn.obs_rms.var, dtype=np.float64)
old_count = old_vn.obs_rms.count
print(f"old vecnorm obs stats dim: {old_mean.shape[0]}")

new_vn = VecNormalize(DummyVecEnv([lambda: A1WalkEnv()]),
                      norm_obs=True, norm_reward=True, clip_reward=10.0)
n = min(old_mean.shape[0], new_vn.obs_rms.mean.shape[0])
new_vn.obs_rms.mean[:n] = old_mean[:n]
new_vn.obs_rms.var[:n]  = old_var[:n]
if new_vn.obs_rms.mean.shape[0] > n:      # the 2 new phase inputs
    new_vn.obs_rms.mean[n:] = 0.0
    new_vn.obs_rms.var[n:]  = 1.0
new_vn.obs_rms.count = old_count
new_vn.save(VN)
print(f"saved expanded vecnorm -> {VN}  (dim {new_vn.obs_rms.mean.shape[0]})")
print("\nDone. Now run: python check_walk_scale.py  then  python train_walk.py")
