import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_visualize as ev
from eval_multiplane import run_plane, summarize

CKPT = str(ROOT / "checkpoints_v4" / "iter_1200")
PLANE = "pc7"
EPISODES = 100
SEED = 1000

# same hard spawns and servo lag as the 10-13 multi-plane eval
STRESS = {
    "departed_alpha_range_deg": [16, 35],
    "departed_bank_range_deg": [0, 90],
    "servo_tau_s": 0.03,
    "servo_rate_per_s": 24,
}
CASES = {
    "plain": None,
    "loading_only": {"fixed": {"mass": 2.12, "iyy": 0.82}},
    "inertia_only": {"fixed": {"iyy": 1.45}},
    "both": {"fixed": {"mass": 2.12, "iyy": 1.19}},
}

ev.BASELINE = None
algo = ev.load_policy(CKPT)
module = algo.get_module()
for label, dr in CASES.items():
    kw = {**STRESS, "airframe_dr_planes": {PLANE: dr}}
    eps, tau = run_plane(module, PLANE, EPISODES, SEED, 1.0, kw)
    r = summarize(eps, tau)
    print(f"{label:13} {r['recovered']}/{r['departed']} recovered  "
          f"alt_lost_ft={r['alt_med']}  outcomes={r['outcomes']}")
algo.stop()