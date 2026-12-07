import collections, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import torch
from ray.rllib.core.rl_module.rl_module import RLModule
from envs.multi_plane_env import MultiPlaneEnv
from envs.baron_wrapper import BaronWrapper

EPISODES = 50
DEPARTED = 1.0   # 1.0 = every flight starts upset; training used 0.5
RUNS = {
    "baron": [f"checkpoints_camel_baron_s{i}" for i in range(3)],
    "nobaron": [f"checkpoints_camel_nobaron_s{i}" for i in range(3)],
}
RC_BASE = dict(
    agent_hz=60,
    initial_altitude_ft=500, altitude_randomization_ft=100,
    initial_airspeed_kts=30, airspeed_randomization_kts=4,
    departed_airspeed_range_kts=(12, 18),
    departed_yaw_rate_range=(1.5, 3.0),
    wind_randomization_fps=4,
)


def make_plain():
    return MultiPlaneEnv({**RC_BASE, "planes": ["Camel"], "departed_start_prob": DEPARTED})


envs = {"baron": BaronWrapper(make_plain()), "nobaron": make_plain()}


def evaluate(side, folder):
    env = envs[side]
    low, high = env.action_space.low, env.action_space.high
    n = env.action_space.shape[0]
    path = os.path.join(ROOT, folder, "final", "learner_group", "learner",
                        "rl_module", "default_policy")
    module = RLModule.from_checkpoint(path)
    returns, lengths, outcomes = [], [], collections.Counter()
    for ep in range(EPISODES):
        obs, _ = env.reset(seed=1000 + ep)
        done, total, steps, info = False, 0.0, 0, {}
        while not done:
            with torch.no_grad():
                out = module.forward_inference(
                    {"obs": torch.from_numpy(obs).float().unsqueeze(0)})
            a = np.clip(out["action_dist_inputs"][0].numpy()[:n], -1, 1)
            a = low + (a + 1) / 2 * (high - low)   # [-1,1] -> action range
            obs, r, term, trunc, info = env.step(a.astype(np.float32))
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
        r = results[side][folder] = evaluate(side, folder)
        print(f"{folder:<28} return {r['return_mean']:>8.1f}  length {r['length_mean']:>6.1f}  "
              f"recovered {r['recovered']}/{EPISODES}  {r['outcomes']}", flush=True)

print("\n--- Per side (mean and spread across training runs) ---")
for side, runs in results.items():
    if not runs:
        continue
    m = [r["return_mean"] for r in runs.values()]
    rec = [r["recovered"] for r in runs.values()]
    print(f"{side:<8} runs={len(m)}  return {np.mean(m):.1f} +/- {np.std(m):.1f}  "
          f"(best {max(m):.1f}, worst {min(m):.1f})  recovered avg {np.mean(rec):.1f}/{EPISODES}")

os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
json.dump(results, open(os.path.join(ROOT, "results", "camel_multiseed.json"), "w"), indent=2)