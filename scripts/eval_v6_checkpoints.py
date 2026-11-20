import glob, os, re, subprocess, sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_LAST = 3  # how many of the latest checkpoints to evaluate

# Find which iteration numbers exist in every run folder
runs = sorted(glob.glob(os.path.join(ROOT, "checkpoints_memexp", "*_v6rob_s*")))
counts = Counter()
for run in runs:
    for d in glob.glob(os.path.join(run, "iter_*")):
        counts[int(re.search(r"iter_(\d+)$", d).group(1))] += 1
common = sorted(i for i, c in counts.items() if c == len(runs))
iters = common[-N_LAST:]
print("runs:", len(runs), "| evaluating iters:", iters)

env = {**os.environ, "PYTHONPATH": ROOT}
for it in iters:
    paths = [os.path.join(r, f"iter_{it}") for r in runs]
    out = os.path.join(ROOT, "logs", "eval", f"rob_v6_iter{it}.json")
    subprocess.run(
        [sys.executable, "scripts/eval_robustness_v5.py",
         "--runs", *paths, "--out", out],
        cwd=ROOT, env=env, check=True)