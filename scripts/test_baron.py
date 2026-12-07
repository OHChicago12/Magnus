import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from envs.jsbsim_env import JSBSimEnv
from baron.advisor import Baron

PITCH_SIGN = 1   # flip to -1 if pitch runs away

env = JSBSimEnv()
obs, info = env.reset(seed=0)
f = env.fdm
baron = Baron()

for i in range(1200):
    aileron = float(np.clip(2.0 * (0.6 - obs[0]) - 0.3 * obs[3], -1, 1))
    elevator = float(np.clip(PITCH_SIGN * (0.02 * f["velocities/h-dot-fps"] + 0.3 * obs[4]), -1, 1))
    obs, _, terminated, truncated, info = env.step([aileron, elevator, 0, 0.6])
    msg = baron.update(obs[0], obs[1], obs[2],
                       f["velocities/v-north-fps"], f["velocities/v-east-fps"],
                       f["velocities/v-down-fps"], info["g_load"])
    if i % 150 == 149:
        print(f"true {obs[6]:5.1f} | alpha {msg['alpha']:5.1f} ±{msg['alpha_band']:4.1f} "
              f"{msg['stall']:7s} | g {msg['g_load']:4.2f} {msg['g_status']:7s} | wind trusted: {msg['wind_trusted']}")
    if terminated or truncated:
        break