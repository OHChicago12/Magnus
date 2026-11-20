import sys, pathlib, collections
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np, torch
import eval_visualize as ev
import train_memory_experiment as tm

ckpt, name = sys.argv[1], sys.argv[2]   # name: control or memory8
N = 30

algo = ev.load_policy(str(ROOT / ckpt))
module = algo.get_module()
env = tm.make_env({"planes": ["t6texan2"], "history": tm.HISTORY[name],
                   "perturb": {"max_latency": 6, "max_noise": 1.0}})
ad = env.ad
low, high = env.action_space.low, env.action_space.high

counts = collections.Counter()
pinned_by = collections.defaultdict(list)
flips_by = collections.defaultdict(list)
first_crash = None
first_rec = None

for ep in range(N):
    obs, _ = env.reset(seed=1000 + ep)
    done, rows, pinned, steps = False, [], 0.0, 0
    flips, prev = 0, 0
    while not done:
        with torch.no_grad():
            o = module.forward_inference({"obs": torch.from_numpy(obs)[None]})
        a = np.clip(o["action_dist_inputs"][0].numpy()[:ad], low, high)
        s = int(np.sign(a[2])) if abs(a[2]) > 0.2 else 0
        if s != 0:
            if prev != 0 and s != prev:
                flips += 1
            prev = s        
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
        if steps % 20 == 0:
            rows.append((steps, np.round(obs[-(env.od + ad):], 1)))
        pinned += float(np.mean(np.abs(a) > 0.95))
        steps += 1
    reason = info.get("termination_reason") or ("truncated" if trunc else "unknown")
    counts[reason] += 1
    pinned_by[reason].append(pinned / steps)
    flips_by[reason].append(100 * flips / steps)
    if reason == "crashed" and first_crash is None:
        first_crash = rows
    if reason == "recovered" and first_rec is None:
        first_rec = rows

print(name, ckpt, dict(counts))
for k, v in pinned_by.items():
    print(f"{k}: controls pinned {100 * np.mean(v):.0f}% of steps")
for k, v in flips_by.items():
    print(f"{k}: third action flips sign {np.mean(v):.1f} times per 100 steps")
for label, tr in [("first crash", first_crash), ("first recovery", first_rec)]:
    if tr:
        print(f"{label} (step, alpha/beta/airspeed are columns 7-9, last 4 = actions):")
        for s, r in tr:
            print(s, r)
algo.stop()