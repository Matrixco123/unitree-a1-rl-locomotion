# Teaching a Robot Dog to Stand Up: The Complete Story

*The Unitree A1 sit-to-stand project, explained from zero.*

---

## 1. What this project is

We taught a simulated four-legged robot (a Unitree A1, which is a real robot dog you can buy) to stand up from a sitting position and hold that stand — on flat ground, on slopes, on stairs, and on rough rocky ground. We never told it *how* to stand. Instead, we used **reinforcement learning (RL)**: the robot tries things, gets a score for what it did, and gradually figures out on its own which movements earn a high score.

The robot lives inside **MuJoCo**, a physics simulator. MuJoCo computes gravity, contact between feet and ground, friction, motor forces — everything a real world would do — thousands of times per second. Our robot is not a video game character following an animation; every motion it makes is the result of physics acting on motor commands.

By the end, the robot stands up smoothly from a full sit in about 0.7 seconds, on all four terrains, 100% of the time, and holds the stand perfectly still for the rest of the episode. It also generalizes: it handles slope angles it was never trained on.

---

## 2. The fundamentals, in plain language

### The environment (env.py)

An RL "environment" is the world plus its rules. Ours contains four things you need to understand:

**Observation** — what the robot can sense. Ours senses its 12 joint angles, 12 joint speeds, which way gravity points relative to its body (so it knows if it's tilted), and how its body is moving. Importantly, it has *no eyes*: it cannot see the terrain. It only feels its own body. We stack the last 3 sensor snapshots so it can perceive change over time.

**Action** — what the robot can do. Every 20 milliseconds, the policy outputs 12 numbers between -1 and 1, one per joint. Each number means "move this joint's target angle this far from the default standing pose." The robot's motors then try to reach those target angles.

**Reward** — the score, computed every step. This is where all the design lives. Ours pays the robot for: being upright, having its body at standing height, moving its joints toward the standing pose, and holding still once standing. It charges the robot for: tilting, jerky commands, having feet off the ground, vertical bouncing, body wobble, drifting sideways, and unnatural joint poses. The robot's entire personality is shaped by this list of prices.

**Termination** — when an episode ends. Falling over ends the episode (with a -20 penalty). Otherwise it runs 6 seconds (300 steps) and success means: still standing at the end.

### The learning algorithm (PPO)

We use **PPO (Proximal Policy Optimization)** from the Stable-Baselines3 library. You don't need its math; you need its personality: PPO collects a batch of experience, then improves the policy a *little* — never a huge jump — because a big change to a walking-balance policy usually breaks it. The `target_kl` setting is a safety brake that stops an update that's changing the policy too much.

The policy itself is a small neural network (two layers of 256 neurons) that maps observations to actions.

### The timing structure (this turned out to be crucial)

Physics runs at 500 Hz (every 2 ms). The policy decides at 50 Hz (every 20 ms) — each decision is held for 10 physics steps. This 10× ratio is called **decimation** and every working legged robot, real or simulated, is built this way. We initially didn't do this, and it silently broke everything (explained below).

### Training vs evaluation

`train.py` runs 4 copies of the environment in parallel, feeds experience to PPO, and saves the policy (`a1_stand.zip`) plus observation-normalization statistics (`a1_vecnorm.pkl`). `eval.py` loads those files and runs the policy deterministically with a 3D viewer so we can watch, printing a scoreboard: success per terrain, time-to-stand, why each episode ended, how far the robot drifted, and how much reward it earned.

### The terrains (terrain.py)

Each episode randomly picks one of four worlds, generated fresh as MuJoCo XML: flat grass, a 3–9° hillside, concrete stairs with a landing, or rolling rough ground made of overlapping mounds with rocks poking through. A curriculum makes early training mostly flat, adding harder terrains as training progresses. We also randomize the robot's mass, friction, spawn pose, and motor strength slightly every episode (**domain randomization**) so the policy can't memorize one exact world.

---

## 3. The story: what went wrong and how we found it

This project's real education was not the RL — it was the debugging. The robot kept *jumping* instead of standing, for weeks, through every fix we threw at it. Here is the honest history.

### Act I: The dead reward code

The reward had a penalty for being airborne. It never fired — not once in any training run — because the variables `feet_up` and `grounded` were **hardcoded** to fixed values instead of computed from actual foot contacts. Jumping was literally free. We fixed the computation... 

### Act II: ...but the foot IDs were wrong

...and discovered the foot detection was reading the wrong body parts entirely. The code assumed the last four bodies in the model were the feet. They weren't: it was watching one rear calf, one hip, and one thigh. The A1's "feet" are actually spheres attached to the calf bodies (FR_calf, FL_calf, RR_calf, RL_calf — IDs 4, 7, 10, 13). Every foot-related signal in the project's history had been garbage. A small debug script that printed every contact MuJoCo saw settled it in minutes — a theme that will repeat.

### Act III: The reward asked for the jump all along

Even with contacts fixed, the robot jumped. Eventually we measured something nobody had checked: **the target height (0.43 m) was physically impossible for a standing A1.** We spawned the robot in its standing pose, let it settle, and measured: the trunk rests at ~0.32 m. The height reward's peak could only ever be touched *mid-flight*. For the entire project, the reward function had been politely requesting a leap, and we had been punishing the robot for obeying. One constant changed (0.43 → 0.32, measured, not guessed) and the incentive finally pointed at the ground.

### Act IV: The policy couldn't see the payoff

Still jumpy. The reason was the timing structure: with the policy deciding at 500 Hz and a discount factor of 0.99, the robot effectively cared only about the next 0.2 seconds. The huge reward for standing — hundreds of steps away from the sitting start — was mathematically invisible. Fast ballistic movements were the only thing its short horizon could value. Adding decimation (decide at 50 Hz, physics at 500 Hz) stretched the effective horizon to ~2 seconds. This is why every real legged-RL setup separates control rate from physics rate.

### Act V: The penalties that backfired

Two of our own safety mechanisms turned out to be helping the jump. An "airborne termination" rule (kill the episode if all feet leave the ground) was *capping the losses* of each jump — quick death was cheaper than a long clumsy episode, so dying young became the optimal strategy. We removed the rule and let physics deliver the full bill for a jump; jumps died out within one training run. Separately, an action-smoothness penalty was accidentally computed on the wrong scale and dominated the entire reward 25-to-1, teaching the robot that being alive was expensive — it learned to end episodes as fast as possible. We only saw this because we finally added proper logging (a Monitor wrapper) — the run before that, we were flying blind.

### Act VI: The ghost conveyor belt

With jumping solved, the robot stood — but drifted backward, ~0.5 m/s, on every terrain except stairs, and no penalty could stop it. So we stopped patching and measured. A zero-policy test (command "hold the standing pose," do nothing else) showed **the robot drifted backward with no policy involved at all.** The plant itself was broken. We eliminated suspects one test at a time: not the pose (Unitree's own official stance drifted too), not solver friction settings, not the ball-shaped feet rolling. The "statue test" — joints frozen rigid — stood perfectly still, proving physics was fine and the *control loop* was pumping energy. Then the fingerprint: raising the damping gain made drift *worse*, which is impossible for real damping.

The culprit: **the robot's motors were position servos, not torque motors.** Our code had hand-rolled a PD controller and written its computed *torques* into a channel MuJoCo interpreted as *target angles*, clamped to the joint limits. For the entire project, the servos had been receiving bang-bang commands slammed against their limits. The fix deleted code: the target angle *is* the command. The drift went from 3.4 meters to 0.000. The backward tilt and much of the jerkiness died with it — all one bug wearing different costumes.

### Act VII: Making it look right

The rest was refinement, each with its own small discovery. The robot stood up violently in 0.1 s: we added a **rate limiter** (commands may move at most 0.02 rad per step) so a hop physically cannot be commanded and the rise takes ~0.7 s. Time-to-stand refused to slow down: turned out the *spawn* was ejecting the robot upward because its legs started inside the floor — fixed with a settle phase (0.2 s of physics inside reset, then zero velocities). Then we noticed the robot never truly sat: the action space (default pose ± 0.6 rad) cannot even represent the sitting pose — but the servos can, so the settle now holds the true sit and the rate limiter walks the command out of it. The viewer ran faster than real time (fixed with playback pacing) and its camera didn't follow the robot (fixed with a tracking camera).

### Act VIII: Honest measurement

Our success metric was "trunk above 0.24 m" — in *world* coordinates. On stairs and mounds, a robot standing perfectly on raised ground read as too short, and at one point a robot dying mid-flight at the right altitude read as a success. We fixed this in stages: first a raycast measuring height above the ground under the trunk, then the final version — height above the **average level of the feet currently touching the ground**, which is where the robot actually stands. The support estimate only updates while feet touch ground, so lifting the feet can't cheat it. Every number in the scoreboard is now honest on every terrain.

### The terrain refinements

Stairs: the original steps were 0.25 m deep — shorter than the robot — so it spawned with its front feet embedded in the next step's face. Steps became 0.6 m with a 0.9 m landing, extended backward because we measured the robot slides ~0.15 m back while rising. Slope: originally tilted sideways relative to the camera (invisible) and only 2°; now 3–9°, tilted so the robot faces uphill and the viewer sees the grade. Rough: evolved from decorative pebbles the robot never touched into rolling ground made of ~100 overlapping mounds (gentler near the spawn), with rocks breaking through and stiffened contacts so feet don't visibly sink.

---

## 4. The method: rules we learned the hard way

**Measure before patching.** Every major breakthrough came from a small debug script, not a clever fix: printing contacts exposed the foot IDs; a settle test exposed the impossible height; a zero-action test exposed the drift; a statue test exonerated physics; printing actuator metadata exposed the servo bug. Ten minutes of measurement repeatedly beat weeks of reward tuning.

**Change one thing at a time, and predict the result first.** Before each run we wrote down what should happen (e.g. "flat episodes will stop dying at step 8; time-to-stand will read 30+"). When the prediction failed, that itself was information — twice it exposed that our edits had silently never reached the file being run (an editor pointed at a stale copy of the project).

**Instrument everything.** We added: a termination-reason label to every episode, per-episode return and drift distance in the eval printout, a Monitor wrapper for training stats, and a mandatory 30-second reward-scale check (`check_reward_scale.py`) before every run — which exists because a mis-scaled penalty once silently dominated training by 25×.

**Know when to restart vs continue.** Rule: if a change *invalidates what the policy learned* (a bug fix in reward or physics), restart from scratch; if it's tuning (a coefficient, a new penalty, terrain difficulty), continue from the checkpoint. Restarts cost ~30 minutes here; wrong-headed continuations cost days of confusion.

**Penalties can't beat incentives.** Nine separate mechanisms failed to stop jumping while the reward's own peak was reachable only by jumping. When a behavior survives large price increases, stop raising prices and ask what is *paying* for the behavior.

---

## 5. Where the project stands

**Final results.** All four terrains: 5/5 success, time-to-stand 30–40 steps (0.6–0.8 s). Slope robustness sweep at fixed angles: 20/20 at 2°, 4°, 6°, and 10°, 19/20 at 8° — 99/100 overall, including strong performance beyond the original training range. Zero drift (final positions within centimeters of the spawn). No jump, no backward tilt, a visibly smooth press from a true sit.

**The current design, in one paragraph.** A 50 Hz policy commands joint-angle targets (default pose ± 0.6, rate-limited to 0.02 rad/step) to the A1's built-in kp=100 position servos, with physics at 500 Hz. Episodes are 6 s, starting from a settled true sit (or, during training on flat, sometimes from a partially/fully risen pose — "reference state initialization" — so the policy gets dense practice at holding). The reward pays for uprightness, support-relative standing height (0.32 m), joint progress toward the stand, and stillness; it charges for tilt, wobble rates, vertical velocity, sideways velocity, airborne feet, command jerk, and pose deviation. Success = still standing, measured from the feet's support level, at the full 6 seconds.

**The files.** `env.py` (the world, reward, and rules), `terrain.py` (the four world generators), `train.py` (PPO training, checkpointing), `eval.py` (watchable scoreboard evaluation), `sweep_slope.py` (the angle-robustness study), `check_reward_scale.py` (pre-run sanity gate), and a family of `debug_*.py` scripts — each one a fossil of a solved mystery, and collectively the most reusable asset the project produced.

---

## 6. What's next: walking

Standing is a solved chapter. The next one is locomotion: the robot receives a commanded velocity ("move forward at 0.4 m/s") in its observation and must earn reward by tracking it. The stillness bonus and sideways-drift penalty get replaced by velocity-tracking reward; a feet-air-time term encourages a real gait instead of a shuffle; every stability term, the plant, the terrains, the curriculum, and the honest metrics carry over unchanged. It's a genuinely harder problem — expect early training to look clumsy again — but this time the foundation underneath it is verified, instrumented, and understood.

The single most important thing this project taught: when learning fails, the fault is usually not in the learner. It's in the world you built for it — and the only way to find out is to measure that world directly.
