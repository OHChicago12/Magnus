import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch
from ray.rllib.core.rl_module.rl_module import RLModule
from envs.multi_plane_env import MultiPlaneEnv
from envs.baron_wrapper import BaronWrapper

CHECKPOINT = "checkpoints_camel_baron_s0"
EPISODES = 20
RC_BASE = dict(
    agent_hz=60,
    initial_altitude_ft=500, altitude_randomization_ft=100,
    initial_airspeed_kts=30, airspeed_randomization_kts=4,
    departed_airspeed_range_kts=(12, 18),
    departed_yaw_rate_range=(1.5, 3.0),
    wind_randomization_fps=4,
)
env = BaronWrapper(MultiPlaneEnv({**RC_BASE, "planes": ["Camel"], "departed_start_prob": 1.0}))
low, high = env.action_space.low, env.action_space.high
n = env.action_space.shape[0]
module = RLModule.from_checkpoint(os.path.join(
    ROOT, CHECKPOINT, "final", "learner_group", "learner", "rl_module", "default_policy"))

rows, first_trusted = [], []
for ep in range(EPISODES):
    obs, _ = env.reset(seed=1000 + ep)
    done, step, got = False, 0, None
    while not done:
        rows.append(obs[-4:])
        if got is None and obs[-1] > 0.5:
            got = step
        with torch.no_grad():
            out = module.forward_inference({"obs": torch.from_numpy(obs).float().unsqueeze(0)})
        a = np.clip(out["action_dist_inputs"][0].numpy()[:n], -1, 1)
        a = low + (a + 1) / 2 * (high - low)
        obs, _, term, trunc, _ = env.step(a.astype(np.float32))
        done = term or trunc
        step += 1
    first_trusted.append(got)

r = np.array(rows)
names = ["alpha/20", "alpha_band/20", "g_load/4", "wind_trusted"]
print(f"steps recorded: {len(r)}")
for i, nm in enumerate(names):
    print(f"{nm:<14} min {r[:, i].min():>7.2f}  mean {r[:, i].mean():>7.2f}  max {r[:, i].max():>7.2f}")
print(f"wind_trusted on: {100 * r[:, 3].mean():.1f}% of steps")
hit = [g for g in first_trusted if g is not None]
print(f"flights where wind_trusted ever turned on: {len(hit)}/{EPISODES}")
if hit:
    print(f"median step it first turned on: {int(np.median(hit))}")