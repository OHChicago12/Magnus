import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from envs.jsbsim_env import JSBSimEnv
from baron.advisor import Baron

env = JSBSimEnv()
for seed in range(5):
    obs, _ = env.reset(seed=seed, options={"departed": True})
    f = env.fdm
    baron = Baron()
    print(f"seed {seed}")
    for i in range(40):
        obs, _, terminated, truncated, info = env.step([0, 0, 0, 0.6])
        msg = baron.update(obs[0], obs[1], obs[2],
                           f["velocities/v-north-fps"], f["velocities/v-east-fps"],
                           f["velocities/v-down-fps"], info["g_load"])
        if i in (0, 9, 19, 39):
            print(f"  step {i+1:2d} | true {obs[6]:5.1f} | alpha {msg['alpha']:5.1f} ±{msg['alpha_band']:4.1f} "
                  f"{msg['stall']:7s} | g {msg['g_load']:5.2f} {msg['g_status']:7s}")
        if terminated or truncated:
            break