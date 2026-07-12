"""Reproduce the EXACT 4-env training rollout, with progress prints, to see
whether collection is progressing (just slow) or genuinely stuck -- and where.
Prints a line every 200 vec-steps. If you see the lines advancing, it's speed;
if it hangs at one stage with no lines, that stage is the culprit.
"""
import time
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import (
    DummyVecEnv, VecMonitor, VecNormalize)
from env_walk import A1WalkEnv


def make_env():
    return A1WalkEnv()


print("1) building 4-env DummyVecEnv...", flush=True)
t0 = time.perf_counter()
env = DummyVecEnv([make_env] * 4)
print(f"   done in {time.perf_counter()-t0:.1f}s", flush=True)

print("2) VecMonitor + VecNormalize.load...", flush=True)
t0 = time.perf_counter()
env = VecMonitor(env)
env = VecNormalize.load("a1_walk_vecnorm.pkl", env)
env.training = True
env.norm_reward = True
print(f"   done in {time.perf_counter()-t0:.1f}s", flush=True)

print("3) PPO.load...", flush=True)
t0 = time.perf_counter()
model = PPO.load("a1_walk", env=env)
print(f"   done in {time.perf_counter()-t0:.1f}s", flush=True)

print("4) env.reset (4 envs)...", flush=True)
t0 = time.perf_counter()
obs = env.reset()
print(f"   done in {time.perf_counter()-t0:.1f}s", flush=True)

print("5) rollout (2048 vec-steps = 8192 env-steps)...", flush=True)
t0 = time.perf_counter()
for i in range(2048):
    actions, _ = model.predict(obs, deterministic=False)
    obs, rewards, dones, infos = env.step(actions)
    if (i + 1) % 200 == 0:
        el = time.perf_counter() - t0
        print(f"   {(i+1)*4:5d} env-steps in {el:5.1f}s "
              f"({(i+1)*4/el:4.0f} steps/s)", flush=True)
print(f"rollout complete in {time.perf_counter()-t0:.1f}s", flush=True)
