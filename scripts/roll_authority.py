import os, sys
import numpy as np

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_memory_experiment_v8 import ENV_KWARGS
from envs.multi_plane_env import MultiPlaneEnv

PLANES = ["c172p_rc", "pc7", "p51d", "t6texan2", "Camel"]
STEPS = 15

print(f"{'plane':10s} {'peak roll rate':>15s} {'bank change (deg)':>18s}")
for plane in PLANES:
    env = MultiPlaneEnv({**ENV_KWARGS, "planes": [plane], "departed_start_prob": 0.0})
    peaks, banks = [], []
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        bank0, ps = obs[0], []
        for _ in range(STEPS):
            obs, *_ = env.step(np.array([1.0, 0.0, 0.0, 0.5], dtype=np.float32))
            ps.append(abs(obs[3]))
        peaks.append(max(ps))
        banks.append(abs(np.degrees(obs[0] - bank0)))
    env.close()
    print(f"{plane:10s} {np.mean(peaks):15.2f} {np.mean(banks):18.1f}")