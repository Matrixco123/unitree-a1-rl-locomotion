import mujoco
import numpy as np
from env import A1StandEnv

env = A1StandEnv()
env.reset()

# settle the robot onto the ground
for _ in range(50):
    env.data.ctrl[:] = 0
    mujoco.mj_step(env.model, env.data)

print("=== foot_ids and their names ===")
for fid in env.foot_ids:
    name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_BODY, fid)
    print(f"  body id {fid}: {name}")

print(f"\n=== active contacts: {env.data.ncon} ===")
for i in range(env.data.ncon):
    c = env.data.contact[i]
    g1n = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
    g2n = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
    b1 = env.model.geom_bodyid[c.geom1]
    b2 = env.model.geom_bodyid[c.geom2]
    b1n = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_BODY, b1)
    b2n = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_BODY, b2)
    print(f"  geom '{g1n}' (body '{b1n}', id {b1})  <->  geom '{g2n}' (body '{b2n}', id {b2})")