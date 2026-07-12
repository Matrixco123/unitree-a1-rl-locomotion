import numpy as np
from env import A1StandEnv

env = A1StandEnv()
env.rsi_prob = 1.0
env.forced_terrain = "flat"
obs, _ = env.reset()
env._airborne_limit = 10**9   # disable the kill for this measurement only
print(f"spawn h={env.data.qpos[2]:.3f}  TARGET={env.TARGET_HEIGHT:.3f}  ncon={env.data.ncon}")

for t in range(1500):
    obs, r, term, trunc, info = env.step(np.zeros(env.act_dim))
    if t % 100 == 0 or term:
        print(f"t={t:3d}  h={env.data.qpos[2]:.3f}  ncon={env.data.ncon}  "
              f"r={r:.1f}  term={term}  reason={info.get('term_reason')}")
    if term or trunc:
        break