import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from envs.jsbsim_env import JSBSimEnv
from baron.stall import alpha_with_band, stall_status

env = JSBSimEnv()
for seed in range(5):
    obs, _ = env.reset(seed=seed, options={"departed": True})
    for i in range(10):
        obs, *_ = env.step([0, 0, 0, 0.6])
    f = env.fdm
    est, band = alpha_with_band(obs[0], obs[1], obs[2],
                                f["velocities/v-north-fps"],
                                f["velocities/v-east-fps"],
                                f["velocities/v-down-fps"])
    print(f"true {obs[6]:5.1f}  est {est:5.1f} ±{band:4.1f}  {stall_status(est, band)}")
    bank = obs[0] * 57.3