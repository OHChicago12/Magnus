import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from envs.jsbsim_env import JSBSimEnv
from baron.wind import WindEstimator

PITCH_SIGN = 1   # flip to -1 if pitch runs away

env = JSBSimEnv()
obs, _ = env.reset(seed=0)
f = env.fdm
true_n = env._last_spawn_params["wind_north_fps"]
true_e = env._last_spawn_params["wind_east_fps"]
est = WindEstimator()

for i in range(1200):
    aileron = float(np.clip(2.0 * (0.6 - obs[0]) - 0.3 * obs[3], -1, 1))
    elevator = float(np.clip(PITCH_SIGN * (0.02 * f["velocities/h-dot-fps"] + 0.3 * obs[4]), -1, 1))
    obs, _, terminated, truncated, _ = env.step([aileron, elevator, 0, 0.6])
    est.update(f["velocities/v-north-fps"], f["velocities/v-east-fps"], f["velocities/v-down-fps"])
    if i % 150 == 149:
        r = est.estimate()
        out = "rejected" if r is None else f"N {r[0]:5.1f}  E {r[1]:5.1f}  speed {r[2]:5.1f}"
        print(f"true N {true_n:5.1f}  E {true_e:5.1f} | {out} | bank {obs[0]*57.3:5.1f}")
    if terminated or truncated:
        break