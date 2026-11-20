import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import train_memory_experiment  # noqa: F401  (registers magnus_multi)

import eval_visualize as ev
from eval_multiplane import run_plane

CKPT = str(ROOT / sys.argv[1])
STRESS = {"departed_alpha_range_deg": [16, 35], "departed_bank_range_deg": [0, 90],
          "servo_tau_s": 0.03, "servo_rate_per_s": 24}


def r(x):
    try:
        return round(float(x), 1)
    except Exception:
        return x


ev.BASELINE = None
algo = ev.load_policy(CKPT)
module = algo.get_module()
eps, tau = run_plane(module, "t6texan2", 30, 1000, 1.0, STRESS)
crashed = [e for e in eps if e["termination_reason"] == "crashed"][0]
print("trace keys:", list(crashed["trace"].keys()))
n = len(crashed["trace"]["altitude"])
for i in range(0, n, 20):
    print(i, {k: r(v[i]) for k, v in crashed["trace"].items()
              if hasattr(v, "__len__") and len(v) == n})
algo.stop()