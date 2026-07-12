import time

import mujoco
import mujoco.viewer
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from env import A1StandEnv


model_path = "a1_stand"
norm_path  = "a1_vecnorm.pkl"


raw_env = A1StandEnv()
raw_env.rsi_prob = 0.0
eval_env = DummyVecEnv([lambda: raw_env])
eval_env = VecNormalize.load(norm_path, eval_env)

eval_env.training = False
eval_env.norm_reward = False


model = PPO.load(model_path, env=eval_env)


episode = 0
total_episodes = 0
success_count = 0
time_to_stand_list = []


EPISODES_PER_TERRAIN = 5
PLAYBACK_SPEED = 1.0   # 1.0 = real time, 0.5 = half speed, 0.25 = quarter speed
CTRL_DT = 0.02         # one policy step = 20 ms of sim time
terrain_stats = {t: {"success": 0, "total": 0, "tts": []}
                 for t in ["flat", "slope", "stairs", "rough"]}

episode = 0
for terrain in ["flat", "slope", "stairs", "rough"]:
    raw_env.forced_terrain = terrain

    for _ in range(EPISODES_PER_TERRAIN):
        episode += 1
        obs = eval_env.reset()
        ep_ret = 0.0

        with mujoco.viewer.launch_passive(
            raw_env.model,
            raw_env.data
        ) as viewer:

            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = 1   # trunk
            viewer.cam.distance = 2.5
            viewer.cam.azimuth = 90
            viewer.cam.elevation = -20

            while viewer.is_running():
                step_start = time.perf_counter()

                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, info = eval_env.step(action)
                ep_ret += float(reward[0])
                done = done[0] if isinstance(done, np.ndarray) else done

                if raw_env.step_count % 50 == 0:
                    h = raw_env.data.qpos[2]
                    print(f"[ep {episode} | {terrain}] h={h:.3f}")

                viewer.sync()
                elapsed = time.perf_counter() - step_start
                time.sleep(max(0.0, CTRL_DT / PLAYBACK_SPEED - elapsed))

                if done:
                    ep_info = info[0] if isinstance(info, list) else info

                    print(f"[TERMINATION] terrain={ep_info.get('terrain')}  "
                          f"step={ep_info.get('term_step')}  "
                          f"reason={ep_info.get('term_reason')}  "
                          f"h={ep_info.get('final_height', 0):.3f}  "
                          f"upright={ep_info.get('final_upright', 0):.3f}  "
                          f"return={ep_ret:.0f}  "
                          f"x={ep_info.get('final_x', 0):.2f}  "
                          f"y={ep_info.get('final_y', 0):.2f}")

                    stats = terrain_stats[terrain]
                    stats["total"] += 1
                    if ep_info.get("stood"):
                        stats["success"] += 1
                        if ep_info.get("time_to_stand") is not None:
                            stats["tts"].append(ep_info["time_to_stand"])
                    break

print("\n" + "=" * 60)
print("PER-TERRAIN RESULTS")
print("=" * 60)
for terrain, s in terrain_stats.items():
    rate = 100.0 * s["success"] / max(s["total"], 1)
    tts  = np.mean(s["tts"]) if s["tts"] else float("nan")
    print(f"{terrain:<8} | success {s['success']}/{s['total']} ({rate:.0f}%) "
          f"| avg time-to-stand {tts:.0f} steps")
print("=" * 60)