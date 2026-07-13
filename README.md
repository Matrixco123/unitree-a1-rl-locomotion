# Unitree A1 RL Locomotion

![Unitree A1 sit-to-stand and walking demo](demo.gif)

Reinforcement learning for a simulated Unitree A1 quadruped in **MuJoCo**, trained with **PPO** (Stable-Baselines3). The robot learns to rise from a sitting position to a stable stand, walk on a velocity command, and climb stairs, across flat, slope, stairs, and rough terrain.

It started as a technical assignment (terrain-robust sit-to-stand) and grew into a full sit → stand → walk → stair-climb pipeline.

## Demo

Videos for each terrain (multiple camera angles) are linked here: https://drive.google.com/drive/folders/1b8TTH8uTZYsqWpDUQsFvzKIiqFhKREyO?usp=sharing&pli=1

## What it does

- **Sit → stand:** from a folded sitting pose to a stable stand on flat, slope, stairs, and rough ground, within a 2–5 s transition.
- **Walking:** a velocity-commanded diagonal **trot** across the terrains.
- **Stairs:** a terrain-height sensor ("scandots") added to the observation lets the policy *see* the step and lift onto it, instead of only stabilising.
- **Robustness:** domain randomization on terrain geometry, friction, mass/inertia, and actuator noise.

## Method

**Control.** The policy runs at 50 Hz and outputs joint **position targets**; MuJoCo steps at 500 Hz (10× decimation). Targets are rate-limited for smooth motion.

**Observations (proprioception).** Joint positions and velocities, IMU/base orientation (projected gravity), base linear and angular velocity, with a 3-frame history stack. For the walking stage, a velocity command and a gait-phase clock are appended; for stairs, a 5×5 grid of terrain-height samples around the base.

**Actions.** 12 joint position targets (one per actuator).

**Reward (high level).** Uprightness, support-relative height, and joint progress for standing; velocity tracking plus a phase-clock gait term (for a symmetric trot) and foot-slip / airborne / smoothness penalties for walking.

**Algorithm.** PPO (on-policy), MLP policy `[256, 256]`, with `target_kl` early stopping and observation normalization (VecNormalize).

**Training budget.** The final walking policy trained for roughly 6M environment steps, with standing a comparable budget. Across the whole project, including all the retraining after each environment bug above, total steps ran well over 100M — a concrete measure of how costly a wrong environment is. PPO is on-policy and sample-hungry by design, so these are expected budgets.

## The interesting part: debugging

The hardest problem was a persistent "jumping" behaviour that resisted weeks of reward changes. It was not the RL. The environment was feeding the policy wrong information, and every real fix came from *measuring the environment directly* rather than tuning the reward. A few of the bugs found and fixed:

- **Foot-contact detection read the wrong body IDs** — every contact-based signal was garbage until corrected.
- **The target standing height was set above what the leg kinematics could physically reach**, so the reward's peak was only touchable mid-jump.
- **Control-frequency / horizon mismatch:** deciding at 500 Hz made the discounted reward horizon ~0.2 s, so the standing payoff was invisible; decimation to 50 Hz fixed it.
- **Actuator model mismatch:** the controller wrote torque-scale values into actuators the simulator interprets as *position servos*, which made the robot skate. Removing the hand-rolled PD (target angle = command) fixed drift, tilt, and jerk at once.

Takeaway: when the learning is not working, the environment is usually the first place to look.

## Repository layout

| File | Purpose |
|------|---------|
| `env.py` | Stand environment (plant, reward, terrain loading) |
| `env_walk.py` | Walking environment (velocity command, gait reward, scandots) |
| `terrain.py` | Procedural terrain generators (flat / slope / stairs / rough) |
| `train.py`, `train_walk.py` | PPO training (stand / walk) |
| `eval.py`, `eval_walk.py` | Evaluation with viewer + per-terrain scoreboard |
| `render_hd.py`, `render_quad.py` | Offscreen HD / 4-view video rendering |
| `show_walk.py` | Continuous single-window demo per terrain |
| `debug_*.py` | Diagnostic scripts (each one a solved bug) |

## Setup

```bash
pip install mujoco stable-baselines3 gymnasium numpy imageio imageio-ffmpeg
```

This project uses the Unitree A1 model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie). Download it and point `base_xml` in `env.py` at `.../unitree_a1/scene.xml`.

## Usage

```bash
python train.py          # train the stand policy
python eval.py           # watch it, per-terrain results

python train_walk.py     # train the walk policy (continues if a checkpoint exists)
python eval_walk.py      # sit -> stand -> walk evaluation
python render_hd.py      # HD demo videos
```

## Notes

Built with MuJoCo + PPO (Stable-Baselines3) in Python. This was my first end-to-end project in reinforcement learning and physics simulation. Feedback and questions are welcome.
