import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_visualize as ev
from eval_multiplane import run_plane, summarize
from envs.multi_plane_env import MultiPlaneEnv

CKPT = str(ROOT / "checkpoints_v4" / "iter_1200")
PLANE = "t6texan2"
EPISODES = 100
SEED = 1000

BASE = {"agent_hz": 60, "initial_altitude_ft": 500, "altitude_randomization_ft": 100,
        "initial_airspeed_kts": 30, "airspeed_randomization_kts": 4,
        "departed_airspeed_range_kts": (12, 18), "departed_yaw_rate_range": (1.5, 3.0),
        "wind_randomization_fps": 4, "departed_start_prob": 1.0, "vc_drop_prob": 0.0}
STRESS = {"departed_alpha_range_deg": [16, 35], "departed_bank_range_deg": [0, 90],
          "servo_tau_s": 0.03, "servo_rate_per_s": 24}

# pc7 loading / Texan loading, and pc7 relative pitch inertia / Texan's
LOAD_RATIO = 80 / 139
INERTIA_RATIO = 1.21 / 1.76


def measure(dr):
    env = MultiPlaneEnv({"planes": [PLANE], "airframe_dr_planes": {PLANE: dr}, **BASE})
    env.reset(seed=0)
    f = env.fdm
    out = (f["inertia/weight-lbs"], f["inertia/iyy-slugs_ft2"], f["inertia/empty-weight-lbs"])
    env.close()
    return out


W0, I0, E0 = measure(None)
print(f"texan plain: weight {W0:.0f} lb, Iyy {I0:.0f}, empty {E0:.0f}")


def factors(weight_ratio, iyy_ratio):
    """mass and iyy factors that hit a target total weight and Iyy."""
    m = ((weight_ratio * W0) - (W0 - E0)) / E0
    if m < 0.05:
        raise SystemExit("can't reach that weight by scaling empty weight alone")
    _, i1, _ = measure({"fixed": {"mass": m, "iyy": 1.0}})
    _, i2, _ = measure({"fixed": {"mass": m, "iyy": 2.0}})
    f = 1.0 + (iyy_ratio * I0 - i1) / (i2 - i1)
    return m, f


relative = LOAD_RATIO * INERTIA_RATIO
CASES = {"plain": None}
for label, (wr, ir) in {
    "loading_down": (LOAD_RATIO, LOAD_RATIO),           # lighter, relative inertia unchanged
    "inertia_down": (1.0, INERTIA_RATIO),               # same weight, less pitch inertia
    "both_down": (LOAD_RATIO, LOAD_RATIO * INERTIA_RATIO),
}.items():
    m, f = factors(wr, ir)
    CASES[label] = {"fixed": {"mass": m, "iyy": f}}
    w, i, _ = measure(CASES[label])
    print(f"{label}: weight {w:.0f} lb ({w / W0:.2f}x), Iyy {i:.0f} ({i / I0:.2f}x)")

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