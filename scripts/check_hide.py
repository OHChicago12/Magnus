import os, sys
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_memory_experiment_v8 import make_env

env = make_env({"planes": ["c172p_rc"], "history": 1, "hide": ["alpha", "beta", "vc"],
                "perturb": {"max_latency": 6, "max_noise": 1.0}})
obs, _ = env.reset(seed=0)
print([round(float(x), 3) for x in obs[:9]])
for _ in range(5):
    obs, *_ = env.step(env.action_space.sample())
print([round(float(x), 3) for x in obs[:9]])