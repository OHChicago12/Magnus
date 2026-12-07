import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from envs.jsbsim_env import JSBSimEnv
from baron.wind import WindEstimator
from baron.stall import alpha_with_band

PITCH_SIGN = 1   # flip to -1 if pitch runs away

env = JSBSimEnv()
obs, _ = env.reset(seed=0)
f = env.fdm
est = WindEstimator()

for i in range(1200):
    aileron = float(np.clip(2.0 * (0.6 - obs[0]) - 0.3 * obs[3], -1, 1))
    elevator = float(np.clip(PITCH_SIGN * (0.02 * f["velocities/h-dot-fps"] + 0.3 * obs[4]), -1, 1))
    obs, _, terminated, truncated, _ = env.step([aileron, elevator, 0, 0.6])
    vn, ve, vd = f["velocities/v-north-fps"], f["velocities/v-east-fps"], f["velocities/v-down-fps"]
    est.update(vn, ve, vd)
    wind = est.trusted()
    if i % 150 == 149:
        a0, b0 = alpha_with_band(obs[0], obs[1], obs[2], vn, ve, vd)
        a1, b1 = alpha_with_band(obs[0], obs[1], obs[2], vn, ve, vd, wind=wind)
        tag = "wind trusted" if wind is not None else "wind unknown"
        print(f"true {obs[6]:5.1f} | no wind est {a0:5.1f} ±{b0:4.1f} | with est {a1:5.1f} ±{b1:4.1f} ({tag})")
    if terminated or truncated:
        break