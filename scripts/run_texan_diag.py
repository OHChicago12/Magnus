import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_visualize as ev
from eval_multiplane import run_plane

CKPT = str(ROOT / "checkpoints_v4" / "iter_1200")
STRESS = {"departed_alpha_range_deg": [16, 35], "departed_bank_range_deg": [0, 90],
          "servo_tau_s": 0.03, "servo_rate_per_s": 24}

ev.BASELINE = None
algo = ev.load_policy(CKPT)
module = algo.get_module()
for label, alt in {"start 500": 500, "start 1500": 1500}.items():
    eps, tau = run_plane(module, "t6texan2", 100, 1000, 1.0,
                         {**STRESS, "initial_altitude_ft": alt})
    rec = sum(e["termination_reason"] == "recovered" for e in eps)
    print(f"{label}: tau {tau:.2f}, recovered {rec}/100")
    crashed = [e for e in eps if e["termination_reason"] == "crashed"][:5]
    for e in crashed:
        a, p = e["trace"]["altitude"], e["trace"]["pitch"]
        print(f"   crash after {len(a)} steps, altitude {a[0]:.0f} -> {a[-1]:.0f} ft, "
              f"pitch {min(p):.0f} to {max(p):.0f} deg")
algo.stop()