"""Inspect the current gait and verify the diagonal foot pairing BEFORE adding
a trot-symmetry reward.

Runs the walk policy on flat and prints a contact timeline for the four feet
(FR, FL, RR, RL) plus phase correlations.

A trot = the diagonal pairs move together and the two diagonals alternate:
  FR + RL  in phase, FL + RR in phase, and those two pairs anti-phase.
So we WANT FR-RL and FL-RR strongly positive, and the cross pairs negative.
If they're not, the gait isn't a clean trot and the symmetry reward will help.
"""
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from env_walk import A1WalkEnv

walk_model = PPO.load("a1_walk")
vn = VecNormalize.load("a1_walk_vecnorm.pkl", DummyVecEnv([lambda: A1WalkEnv()]))
vn.training = False

sim = A1WalkEnv()
sim.forced_terrain = "flat"
sim.reset()
sim.cmd_vx = 0.40

labels = ["FR", "FL", "RR", "RL"]          # order of sim.foot_ids
rows = {l: "" for l in labels}
contacts = {l: [] for l in labels}

for t in range(80):
    obs_n = vn.normalize_obs(sim.get_obs().reshape(1, -1))
    a, _ = walk_model.predict(obs_n, deterministic=True)
    sim.step(np.asarray(a).reshape(-1))
    down = set()
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        for fid in sim.foot_ids:
            if (sim.model.geom_bodyid[c.geom1] == fid
                    or sim.model.geom_bodyid[c.geom2] == fid):
                down.add(fid)
    for j, fid in enumerate(sim.foot_ids):
        on = fid in down
        rows[labels[j]] += "#" if on else " "
        contacts[labels[j]].append(1 if on else 0)

print("Contact timeline (# = foot on ground), 80 steps on flat, cmd=0.40:\n")
for l in labels:
    print(f"  {l}: |{rows[l]}|")

c = {l: np.array(contacts[l]) for l in labels}
def corr(a, b):
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])

print("\nDiagonal pairs (want HIGH positive = trot):")
print(f"  FR-RL: {corr(c['FR'], c['RL']):+.2f}    FL-RR: {corr(c['FL'], c['RR']):+.2f}")
print("Cross pairs (want negative = the two diagonals alternate):")
print(f"  FR-FL: {corr(c['FR'], c['FL']):+.2f}    FR-RR: {corr(c['FR'], c['RR']):+.2f}")
print(f"\nduty factor (fraction of time each foot is down):")
for l in labels:
    print(f"  {l}: {c[l].mean():.2f}")
