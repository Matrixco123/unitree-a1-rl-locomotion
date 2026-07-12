"""What ARE the actuators? Torque motors or position servos?

motor (torque):    gaintype=fixed, gainprm[0]=1, biastype=none
position servo:    biastype=affine, gainprm[0]=kp, biasprm=[0,-kp,-kv]
"""
import mujoco
from env import A1StandEnv

env = A1StandEnv()
env.reset()
m = env.model

print(f"nu = {m.nu}\n")
for i in range(min(3, m.nu)):   # first leg is representative
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    print(f"actuator {i}: {name}")
    print(f"  gaintype:  {mujoco.mjtGain(m.actuator_gaintype[i]).name}")
    print(f"  biastype:  {mujoco.mjtBias(m.actuator_biastype[i]).name}")
    print(f"  gainprm:   {m.actuator_gainprm[i][:3]}")
    print(f"  biasprm:   {m.actuator_biasprm[i][:3]}")
    print(f"  ctrlrange: {m.actuator_ctrlrange[i]}")
    print(f"  forcerange:{m.actuator_forcerange[i]}")
    print()

print("If biastype=affine -> POSITION SERVO: data.ctrl is a target angle,")
print("and the hand-rolled PD has been feeding it torques. That's the bug.")
print("If biastype=none, gainprm[0]=1 -> torque motor, PD wiring is fine.")
