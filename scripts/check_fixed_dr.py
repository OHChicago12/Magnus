import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from envs.multi_plane_env import MultiPlaneEnv

BASE = {"agent_hz": 60, "initial_airspeed_kts": 25, "airspeed_randomization_kts": 4,
        "wind_randomization_fps": 3, "departed_start_prob": 1.0,
        "departed_airspeed_range_kts": (12, 18), "vc_drop_prob": 0.0}
cases = {
    "plain": None,
    "loading_only": {"fixed": {"mass": 2.12, "iyy": 0.82}},
    "inertia_only": {"fixed": {"iyy": 1.45}},
    "both": {"fixed": {"mass": 2.12, "iyy": 1.19}},
}
for label, dr in cases.items():
    env = MultiPlaneEnv({"planes": ["pc7"], "airframe_dr_planes": {"pc7": dr}, **BASE})
    env.reset(seed=0)
    f = env.fdm
    print(label, round(f["inertia/weight-lbs"]), round(f["inertia/iyy-slugs_ft2"]),
          round(f["metrics/Sw-sqft"], 1))