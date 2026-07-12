import mujoco
from env import A1StandEnv

env = A1StandEnv()

mujoco.mj_resetData(env.model, env.data)

env.data.qpos[7:] = env.default_pose

mujoco.mj_forward(env.model, env.data)

print("\nDefault standing pose")
print("Base height:", env.data.qpos[2])

for fid in env.foot_ids:
    name = mujoco.mj_id2name(
        env.model,
        mujoco.mjtObj.mjOBJ_BODY,
        fid
    )
    print(
        f"{name}: {env.data.xpos[fid,2]:.4f}"
    )