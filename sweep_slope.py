"""Slope-angle robustness sweep: evaluate (no training) the current
policy at fixed slope angles, 20 episodes each. Headless -- no viewer.

Success = terrain-relative h > 0.24 and upright > 0.88 at full episode
length (the honest metric).
"""
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import terrain
from terrain import generate_slope
from env import A1StandEnv

ANGLES = [2, 4, 6, 8, 10]
EPISODES = 20

raw_env = A1StandEnv()
raw_env.rsi_prob = 0.0
raw_env.forced_terrain = "slope"
eval_env = DummyVecEnv([lambda: raw_env])
eval_env = VecNormalize.load("a1_vecnorm.pkl", eval_env)
eval_env.training = False
eval_env.norm_reward = False
model = PPO.load("a1_stand", env=eval_env)

print(f"\n{'angle':>6} | {'success':>8} {'avg_tts':>8} {'avg_return':>11} "
      f"{'term reasons (failures)':>24}")
print("-" * 65)

for angle in ANGLES:
    # env.py holds a reference to this same dict -> patching works
    terrain.TERRAIN_GENERATORS["slope"] = (lambda a=angle: generate_slope(a))

    succ, tts_list, rets, fail_reasons = 0, [], [], []
    for ep in range(EPISODES):
        obs = eval_env.reset()
        ep_ret, done = 0.0, False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, dones, infos = eval_env.step(action)
            ep_ret += float(reward[0])
            done = bool(dones[0])
        info = infos[0]
        rets.append(ep_ret)
        if info.get("stood"):
            succ += 1
            if info.get("time_to_stand") is not None:
                tts_list.append(info["time_to_stand"])
        else:
            fail_reasons.append(str(info.get("term_reason")))

    tts = np.mean(tts_list) if tts_list else float("nan")
    reasons = ",".join(sorted(set(fail_reasons))) if fail_reasons else "-"
    print(f"{angle:>5}° | {succ:>4}/{EPISODES} {tts:8.0f} "
          f"{np.mean(rets):11.0f} {reasons:>24}")

print("\nNote: run AFTER the current training round so the policy has")
print("adapted to terrain-relative height. Angles 8-10° exceed the")
print("training range (3-6°) -- those rows measure generalization.")
