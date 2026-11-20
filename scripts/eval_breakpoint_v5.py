"""
Break-point test: pushes latency and noise far past anything seen in training.
Reuses eval_robustness.py (untouched). Writes to its own JSON.

Run from repo root:
  PYTHONPATH=. python scripts/eval_breakpoint_v5.py \
      --runs checkpoints_memexp/memory8_v5rob_s1/iter_1200 checkpoints_memexp/control_v5rob_s2/iter_1200
"""
import argparse, json, os, sys
from ray.rllib.core.rl_module.rl_module import RLModule

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_robustness as er
from train_memory_experiment import HISTORY, TEST_PLANES

CONDITIONS = {
    "latency10": {"latency": 10},
    "latency12": {"latency": 12},
    "latency16": {"latency": 16},
    "latency20": {"latency": 20},
    "latency30": {"latency": 30},
    "noise6": {"noise": 6.0},
    "noise8": {"noise": 8.0},
    "noise12": {"noise": 12.0},
    "noise16": {"noise": 16.0},
    "noise24": {"noise": 24.0},
    "lat8+noise2": {"latency": 8, "noise": 2.0},
    "lat12+noise4": {"latency": 12, "noise": 4.0},
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True,
                   help="include at least one control* policy (used for sensor-spread calibration)")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[4000, 5000, 6000])
    p.add_argument("--out", default="logs/eval/rob_v5_break2.json")
    a = p.parse_args()
    if os.path.basename(a.out) == "robustness_results.json":
        sys.exit("Pick a different --out.")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    policies = {}
    for ckpt in a.runs:
        name = os.path.basename(os.path.dirname(os.path.normpath(ckpt)))
        kind = name.split("_")[0]
        if kind not in ("control", "memory8"):
            print(f"skipping {ckpt}")
            continue
        path = os.path.abspath(os.path.join(ckpt, "learner_group/learner/rl_module/default_policy"))
        policies[name] = (RLModule.from_checkpoint(path), HISTORY[kind])
    names = list(policies)
    calib_name = next(n for n in names if n.startswith("control"))
    print("policies:", names)

    results = {}
    for seed in a.eval_seeds:
        scale = er.calibrate(policies[calib_name][0], 1, TEST_PLANES, seed)
        results[seed] = {n: {} for n in names}
        for n, (module, hist) in policies.items():
            for cname, cond in CONDITIONS.items():
                results[seed][n][cname] = sum(
                    er.run(module, hist, pl, cond, a.episodes, seed, scale) for pl in TEST_PLANES)
            print(f"seed {seed} {n} done", flush=True)
        with open(a.out, "w") as f:
            json.dump(results, f, indent=2)

    total = a.episodes * len(TEST_PLANES) * len(a.eval_seeds)
    print(f"\nRecovered on unseen planes, pooled over seeds (of {total})")
    print(f"{'condition':14s} " + " ".join(f"{n[:18]:>18s}" for n in names))
    for cname in CONDITIONS:
        row = [sum(results[s][n][cname] for s in a.eval_seeds) for n in names]
        print(f"{cname:14s} " + " ".join(f"{v:>18d}" for v in row))


if __name__ == "__main__":
    main()