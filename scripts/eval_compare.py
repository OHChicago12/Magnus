import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch
from ray.rllib.core.rl_module.rl_module import RLModule
from envs.jsbsim_env import JSBSimEnv
from envs.baron_wrapper import BaronWrapper

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("--baron", action="store_true")
p.add_argument("--episodes", type=int, default=50)
p.add_argument("--departed", type=float, default=0.5)
p.add_argument("--out", required=True)
a = p.parse_args()


class PlainEnv(JSBSimEnv):
    def __init__(self, config=None):
        config = config or {}
        super().__init__(
            aircraft=config.get("aircraft", "c172p"),
            agent_hz=config.get("agent_hz", 20),
            departed_start_prob=config.get("departed_start_prob", 0.0),
        )


class BaronEnv(BaronWrapper):
    def __init__(self, config=None):
        super().__init__(PlainEnv(config))


cfg = {"departed_start_prob": a.departed}
env = BaronEnv(cfg) if a.baron else PlainEnv(cfg)

path = os.path.join(os.path.abspath(a.checkpoint),
                    "learner_group", "learner", "rl_module", "default_policy")
module = RLModule.from_checkpoint(path)


def act(obs):
    with torch.no_grad():
        out = module.forward_inference({"obs": torch.from_numpy(obs).float().unsqueeze(0)})
    action = np.clip(out["action_dist_inputs"][0].numpy()[:4], -1, 1)
    action[3] = (action[3] + 1) / 2
    return action.astype(np.float32)


import collections
returns, lengths = [], []
outcomes = collections.Counter()
for ep in range(a.episodes):
    obs, _ = env.reset(seed=1000 + ep)
    done, total, steps, info = False, 0.0, 0, {}
    while not done:
        obs, r, term, trunc, info = env.step(act(obs))
        total += r
        steps += 1
        done = term or trunc
    returns.append(total)
    lengths.append(steps)
    reason = info.get("termination_reason") or ("timed_out" if trunc else "ended_early")
    outcomes[reason] += 1

result = {"eval": {
    "return_mean": float(np.mean(returns)),
    "return_std": float(np.std(returns)),
    "episode_length_mean": float(np.mean(lengths)),
    "episodes": a.episodes,
    "outcomes": dict(outcomes),
}}
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(result, open(a.out, "w"), indent=2)
print(result)