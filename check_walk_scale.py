"""Pre-run reward-scale gate for the walking env (mandatory habit).
Gate: per-step mean within roughly -30 to +15."""
import numpy as np
from env_walk import A1WalkEnv

env = A1WalkEnv()
env.reset()
rewards = []
for i in range(300):
    a = np.random.uniform(-1, 1, env.act_dim)
    obs, r, term, trunc, info = env.step(a)
    rewards.append(r)
    if term or trunc:
        env.reset()
rewards = np.array(rewards)
print(f"per-step reward: min {rewards.min():.1f}  "
      f"mean {rewards.mean():.1f}  max {rewards.max():.1f}")
print("Gate: mean within roughly -30 to +15.")
