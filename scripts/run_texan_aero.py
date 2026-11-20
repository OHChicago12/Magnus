import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_visualize as ev
from eval_multiplane import run_plane
from envs.multi_plane_env import MultiPlaneEnv

CKPT = str(ROOT / "checkpoints_v4" / "iter_1200")
PLANE = "t6texan2"
BASE = {"agent_hz": 60, "initial_altitude_ft": 500, "altitude_randomization_ft": 100,
        "initial_airspeed_kts": 30, "airspeed_randomization_kts": 4,
        "departed_airspeed_range_kts": (12, 18), "departed_yaw_rate_range": (1.5, 3.0),
        "wind_randomization_fps": 4, "departed_start_prob": 1.0, "vc_drop_prob": 0.0}
STRESS = {"departed_alpha_range_deg": [16, 35], "departed_bank_range_deg": [0, 90],
          "servo_tau_s": 0.03, "servo_rate_per_s": 24}

GROUPS = {
    "damping": ["Cmq", "Clp", "Cnr"],
    "stability": ["Cmalpha", "Cnb", "Clb"],
    "authority": ["Cndr", "Clda", "CmDe"],
}
CASES = {"plain": None}
for g, names in GROUPS.items():
    for k in (0.5, 2.0):
        CASES[f"{g} x{k}"] = {"fixed": {"coef": {n: k for n in names}}}


def scaled_names(dr):
    env = MultiPlaneEnv({"planes": [PLANE], "airframe_dr_planes": {PLANE: dr}, **BASE})
    env.reset(seed=0)
    names = sorted(env._airframe_params.get("coef", {}))
    env.close()
    return names


ev.BASELINE = None
algo = ev.load_policy(CKPT)
module = algo.get_module()
for label, dr in CASES.items():
    eps, tau = run_plane(module, PLANE, 100, 1000, 1.0,
                         {**STRESS, "airframe_dr_planes": {PLANE: dr}})
    outcomes = {}
    for e in eps:
        outcomes[e["termination_reason"]] = outcomes.get(e["termination_reason"], 0) + 1
    changed = scaled_names(dr) if dr else []
    print(f"{label:15} {outcomes.get('recovered', 0)}/100  {outcomes}  scaled={changed}")
algo.stop()