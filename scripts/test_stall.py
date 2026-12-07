import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from envs.jsbsim_env import JSBSimEnv
from baron.stall import estimate_alpha_deg

env = JSBSimEnv()
obs, _ = env.reset(seed=0)
for i in range(5):
    obs, reward, terminated, truncated, info = env.step([0, 0, 0, 0.6])
    climb = env.fdm["velocities/h-dot-fps"]
    gspeed = env.fdm["velocities/vg-fps"]
    est = estimate_alpha_deg(obs[1], climb, gspeed)
    print(f"true {obs[6]:.1f}  estimated {est:.1f}")