from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback
from env_walk import A1WalkEnv
import numpy as np
import torch
import os

seed = 42
np.random.seed(seed)
torch.manual_seed(seed)

def make_env():
    return A1WalkEnv()

env = DummyVecEnv([make_env] * 4)
env = VecMonitor(env)

if os.path.exists("a1_walk_vecnorm.pkl"):
    env = VecNormalize.load("a1_walk_vecnorm.pkl", env)
    env.training = True
    env.norm_reward = True
else:
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_reward=10.0)

checkpoint_cb = CheckpointCallback(
    save_freq=50000,
    save_path="./checkpoints_walk/",
    name_prefix="a1_walk",
    save_vecnormalize=True,
)

if os.path.exists("a1_walk.zip"):
    print("Loading existing walk model...")
    model = PPO.load("a1_walk", env=env)
    model.target_kl = 0.03
    model.verbose = 1          # warm-started model had logging off -> re-enable
    model.learning_rate = 1e-4          # 3e-4 tripped KL on step 0 every
    model.lr_schedule = lambda _: 1e-4  # iteration -> learning had stalled
else:
    print("Creating new walk model...")
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=4096,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        max_grad_norm=0.5,
        ent_coef=0.005,
        target_kl=0.03,
        policy_kwargs=dict(
            net_arch=[256, 256],
            log_std_init=-1.0,
        ),
    )

model.learn(
    total_timesteps=2_000_000,
    callback=checkpoint_cb,
    reset_num_timesteps=False,
)

model.save("a1_walk")
env.save("a1_walk_vecnorm.pkl")
print("Walk training complete. Files saved.")
