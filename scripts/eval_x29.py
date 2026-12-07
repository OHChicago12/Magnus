import sys, pathlib, collections
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np, torch
import eval_visualize as ev
import train_memory_experiment_v8 as tm

ckpt = sys.argv[1] if len(sys.argv) > 1 else "checkpoints_memexp/control_v8hid_s2/iter_1200"
name = sys.argv[2] if len(sys.argv) > 2 else "control"      # control or memory8
zero = (len(sys.argv) > 3 and sys.argv[3] == "zero") or False
# For the do-nothing baseline from the Run button, change the line above to: zero = True
PLANES = ["x29_like_0", "x29_like_6", "x29_like_12"]
N = 50

# jet-sized settings (RC units, scaled up by the env), replacing the RC-plane ones
tm.ENV_KWARGS.update(
    initial_airspeed_kts=67, airspeed_randomization_kts=3,
    initial_altitude_ft=1100, altitude_randomization_ft=100,
    departed_airspeed_range_kts=(45, 60), wind_randomization_fps=0,
)

tm.ENV_KWARGS["departed_start_prob"] = 0.0

if not zero:
    algo = ev.load_policy(str(ROOT / ckpt))
    module = algo.get_module()

for plane in PLANES:
    env = tm.make_env({"planes": [plane], "history": tm.HISTORY[name],
                       "perturb": {"max_latency": 0, "max_noise": 0.0},
                       "hide": ["alpha", "beta", "vc"]})
    ad = env.ad
    low, high = env.action_space.low, env.action_space.high
    counts, lengths = collections.Counter(), []
    for ep in range(N):
        obs, _ = env.reset(seed=1000 + ep)
        if ep == 0:
            try:
                print(f"{plane}: start airspeed {env.fdm['velocities/vc-kts']:.0f} kts (expect ~167)")
            except Exception:
                print(f"{plane}: start airspeed n/a")
        done, steps = False, 0
        while not done:
            if zero:
                a = np.zeros(ad, dtype=np.float32)
                if ad >= 4:
                    a[3] = 0.85
            else:
                with torch.no_grad():
                    o = module.forward_inference({"obs": torch.from_numpy(obs)[None]})
                a = np.clip(o["action_dist_inputs"][0].numpy()[:ad], low, high)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
            steps += 1
        reason = info.get("termination_reason") or ("truncated" if trunc else "unknown")
        counts[reason] += 1
        lengths.append(steps)
    print(f"{plane}: {dict(counts)}  median steps {int(np.median(lengths))}\n")

if not zero:
    algo.stop()