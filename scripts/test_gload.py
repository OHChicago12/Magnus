import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from envs.jsbsim_env import JSBSimEnv

env = JSBSimEnv()
env.reset(seed=0)
for i in range(5):
    obs, reward, terminated, truncated, info = env.step([0, 0, 0, 0.6])
    print(round(info["g_load"], 2))