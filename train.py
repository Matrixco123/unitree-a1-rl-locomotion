from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CheckpointCallback
from env import A1StandEnv
import numpy as np
import torch
import os

seed = 42
np.random.seed(seed)
torch.manual_seed(seed)

def make_env():
    return A1StandEnv()

env = DummyVecEnv([make_env] * 4)

from stable_baselines3.common.vec_env import VecMonitor
env = VecMonitor(env)

# Load existing VecNormalize stats if available
if os.path.exists("a1_vecnorm.pkl"):
    env = VecNormalize.load("a1_vecnorm.pkl", env)
    env.training = True
    env.norm_reward = True
else:
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_reward=10.0)

checkpoint_cb = CheckpointCallback(
    save_freq=25000,
    save_path="./checkpoints/",
    name_prefix="a1_stand",
    save_vecnormalize=True,
)

# CONTINUE TRAINING IF CHECKPOINT EXISTS
if os.path.exists("a1_stand.zip"):
    print("Loading existing model...")
    model = PPO.load("a1_stand", env=env)
    model.target_kl = 0.025
    model.learning_rate = 1e-4
    model.lr_schedule = lambda _: 1e-4
else:
    print("Creating new model...")
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=1e-4,
        n_steps=4096,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        max_grad_norm=0.5,
        ent_coef=0.005,
        target_kl=0.025,
        policy_kwargs=dict(
            net_arch=[256, 256],
            log_std_init=-1.0,
        ),
    )

# CONTINUE TRAINING (NOT RESTART)
model.learn(
    total_timesteps=200_000,
    callback=checkpoint_cb,
    reset_num_timesteps=False
)

model.save("a1_stand")
env.save("a1_vecnorm.pkl")

print("Training complete. Files saved.")
