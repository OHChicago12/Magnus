"""
Multi-seed robustness eval for many checkpoints at once. Reuses eval_robustness.py
(untouched) and writes to its own JSON, never robustness_results.json.

Run from repo root:
  PYTHONPATH=. python scripts/eval_robustness_v5.py \
      --runs checkpoints_memexp/*_v5rob_s*/iter_1200 --eval-seeds 1000 2000 3000
Quick test: add --episodes 5 --eval-seeds 1000
"""
import argparse, json, os, sys
from ray.rllib.core.rl_module.rl_module import RLModule

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_robustness as er
from train_memory_experiment import HISTORY, TEST_PLANES

KEEP = ["clean", "latency4", "latency6", "latency8", "noise2.0", "noise4.0"]
CONDITIONS = {k: er.CONDITIONS[k] for k in KEEP}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True,
                   help="checkpoint dirs ending in iter_XXXX; folder name must start with control or memory8")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[1000, 2000, 3000])
    p.add_argument("--out", default="logs/eval/rob_v5.json")
    a = p.parse_args()
    if os.path.basename(a.out) == "robustness_results.json":
        sys.exit("Pick a different --out so the old results aren't overwritten.")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    policies = {}
    for ckpt in a.runs:
        name = os.path.basename(os.path.dirname(os.path.normpath(ckpt)))
        kind = name.split("_")[0]
        if kind not in ("control", "memory8"):
            print(f"skipping {ckpt} (name must start with control or memory8)")
            continue
        path = os.path.abspath(os.path.join(ckpt, "learner_group/learner/rl_module/default_policy"))
        policies[name] = (RLModule.from_checkpoint(path), HISTORY[kind])
    names = list(policies)
    calib_name = next(n for n in names if n.startswith("control"))
    print("policies:", names)

    results = {}  # results[seed][policy][condition][plane] = recovered
    for seed in a.eval_seeds:
        scale = er.calibrate(policies[calib_name][0], 1, TEST_PLANES, seed)
        results[seed] = {n: {} for n in names}
        for n, (module, hist) in policies.items():
            for cname, cond in CONDITIONS.items():
                results[seed][n][cname] = {
                    pl: er.run(module, hist, pl, cond, a.episodes, seed, scale)
                    for pl in TEST_PLANES
                }
            print(f"seed {seed} {n} done", flush=True)
        with open(a.out, "w") as f:  # saved after every seed
            json.dump(results, f, indent=2)

    total = a.episodes * len(TEST_PLANES) * len(a.eval_seeds)
    print(f"\nRecovered on unseen planes, pooled over seeds (of {total})")
    print(f"{'condition':10s} " + " ".join(f"{n[:18]:>18s}" for n in names))
    for cname in CONDITIONS:
        row = [sum(sum(results[s][n][cname].values()) for s in a.eval_seeds) for n in names]
        print(f"{cname:10s} " + " ".join(f"{v:>18d}" for v in row))


if __name__ == "__main__":
    main()