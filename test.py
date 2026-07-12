import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from env import A1StandEnv

model = PPO.load("a1_stand")

eval_env = DummyVecEnv([A1StandEnv])
eval_env = VecNormalize.load("a1_vecnorm.pkl", eval_env)
eval_env.training = False
eval_env.norm_reward = False

raw_env = eval_env.envs[0]
mj_model = raw_env.model
mj_data  = raw_env.data

obs = eval_env.reset()

with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
    while viewer.is_running():
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = eval_env.step(action)

        height  = mj_data.qpos[2]
        z_axis  = mj_data.xmat[1].reshape(3, 3)[:, 2]
        upright = z_axis[2]
        lin_vel = np.linalg.norm(mj_data.qvel[0:3])
        print(f"h={height:.3f} upright={upright:.3f} |v_lin|={lin_vel:.3f}")

        if done:
            obs = eval_env.reset()

        viewer.sync()