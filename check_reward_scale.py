import numpy as np
from env import A1StandEnv

env = A1StandEnv()
env.reset()
rewards = []
for i in range(300):
    a = np.random.uniform(-1, 1, env.act_dim)
    obs, r, term, trunc, info = env.step(a)
    rewards.append(r)
    if term or trunc:
        env.reset()
rewards = np.array(rewards)
print(f"per-step reward: min {rewards.min():.1f}  mean {rewards.mean():.1f}  max {rewards.max():.1f}")