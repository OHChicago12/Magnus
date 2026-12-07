import collections, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch
from ray.rllib.core.rl_module.rl_module import RLModule
from envs.jsbsim_env import JSBSimEnv
from envs.baron_wrapper import BaronWrapper, NoisyObs

EPISODES = 50
RUNS = {
    "baron": [f"checkpoints_noisy10_baron_s{i}" for i in range(3)],
    "nobaron": [f"checkpoints_noisy10_nobaron_s{i}" for i in range(3)],
}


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
        super().__init__(PlainEnv(config), noise_std=(config or {}).get("noise_std", 0.0))


class NoisyEnv(NoisyObs):
    def __init__(self, config=None):
        super().__init__(PlainEnv(config), noise_std=(config or {}).get("noise_std", 0.0))


cfg = {"departed_start_prob": 0.5, "noise_std": 0.10}
envs = {"baron": BaronEnv(cfg), "nobaron": NoisyEnv(cfg)}


def evaluate(side, folder):
    env = envs[side]
    path = os.path.join(ROOT, folder, "final", "learner_group", "learner",
                        "rl_module", "default_policy")
    module = RLModule.from_checkpoint(path)
    returns, lengths, outcomes = [], [], collections.Counter()
    for ep in range(EPISODES):
        env.rng = np.random.default_rng(1000 + ep)
        obs, _ = env.reset(seed=1000 + ep)
        done, total, steps, info = False, 0.0, 0, {}
        while not done:
            with torch.no_grad():
                out = module.forward_inference(
                    {"obs": torch.from_numpy(obs).float().unsqueeze(0)})
            act = np.clip(out["action_dist_inputs"][0].numpy()[:4], -1, 1)
            act[3] = (act[3] + 1) / 2
            obs, r, term, trunc, info = env.step(act.astype(np.float32))
            total += r
            steps += 1
            done = term or trunc
        returns.append(total)
        lengths.append(steps)
        outcomes[info.get("termination_reason") or ("timed_out" if trunc else "ended_early")] += 1
    return {"return_mean": float(np.mean(returns)),
            "length_mean": float(np.mean(lengths)),
            "recovered": outcomes["recovered"],
            "outcomes": dict(outcomes)}


results = {}
for side, folders in RUNS.items():
    results[side] = {}
    for folder in folders:
        if not os.path.isdir(os.path.join(ROOT, folder, "final")):
            print(f"SKIP {folder}: no final checkpoint")
            continue
        results[side][folder] = evaluate(side, folder)
        r = results[side][folder]
        print(f"{folder:<26} return {r['return_mean']:>8.1f}  length {r['length_mean']:>6.1f}  "
              f"recovered {r['recovered']}/{EPISODES}", flush=True)

print("\n--- Per side (mean and spread across training runs) ---")
for side, runs in results.items():
    if not runs:
        continue
    m = [r["return_mean"] for r in runs.values()]
    rec = [r["recovered"] for r in runs.values()]
    print(f"{side:<8} runs={len(m)}  return {np.mean(m):.1f} +/- {np.std(m):.1f}  "
          f"(best {max(m):.1f}, worst {min(m):.1f})  recovered avg {np.mean(rec):.1f}/{EPISODES}")

os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
json.dump(results, open(os.path.join(ROOT, "results", "multiseed_noisy10_trained.json"), "w"), indent=2)