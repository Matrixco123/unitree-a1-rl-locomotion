"""Find the training bottleneck: measure step rate PER TERRAIN and the number
of collision geoms in each. If rough is far slower and has many geoms, that's
what drags the 4-env trainer (envs step sequentially, so the slowest one caps
the whole rollout).
"""
import time
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from env_walk import A1WalkEnv

print("loading model + vecnorm...")
model = PPO.load("a1_walk")
vn = VecNormalize.load("a1_walk_vecnorm.pkl", DummyVecEnv([lambda: A1WalkEnv()]))
vn.training = False

for terrain in ["flat", "slope", "rough"]:
    env = A1WalkEnv()
    env.forced_terrain = terrain
    env.reset()
    ngeom = env.model.ngeom
    obs = env.get_obs()
    t0 = time.perf_counter()
    for i in range(300):
        a, _ = model.predict(vn.normalize_obs(obs.reshape(1, -1)),
                             deterministic=False)
        obs, r, term, trunc, info = env.step(np.asarray(a).reshape(-1))
        if term or trunc:
            env.reset(); obs = env.get_obs()
    dt = time.perf_counter() - t0
    print(f"{terrain:6s}: {300/dt:5.0f} steps/s   ({ngeom} collision geoms)")

print("\nIf rough is much slower with many geoms, that's the bottleneck ->")
print("the fix is fewer mounds in generate_rough (still rough, far faster).")
