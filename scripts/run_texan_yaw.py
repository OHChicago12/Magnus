import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_visualize as ev
from eval_multiplane import run_plane

CKPT = str(ROOT / "checkpoints_v4" / "iter_1200")
STRESS = {"departed_alpha_range_deg": [16, 35], "departed_bank_range_deg": [0, 90],
          "servo_tau_s": 0.03, "servo_rate_per_s": 24}
CASES = {
    "plain": None,
    "yaw_down": {"fixed": {"izz": 0.565}},
    "pitch_yaw_down": {"fixed": {"iyy": 0.56, "izz": 0.565}},
}

ev.BASELINE = None
algo = ev.load_policy(CKPT)
module = algo.get_module()
for label, dr in CASES.items():
    eps, tau = run_plane(module, "t6texan2", 100, 1000, 1.0,
                         {**STRESS, "airframe_dr_planes": {"t6texan2": dr}})
    outcomes = {}
    for e in eps:
        outcomes[e["termination_reason"]] = outcomes.get(e["termination_reason"], 0) + 1
    print(f"{label:15} {outcomes.get('recovered', 0)}/100 recovered  outcomes={outcomes}")
algo.stop()