import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
from envs.multi_plane_env import MultiPlaneEnv, plane_span_ft

DEMO = {"agent_hz": 60, "initial_airspeed_kts": 25, "airspeed_randomization_kts": 4,
        "wind_randomization_fps": 3, "departed_start_prob": 1.0,
        "departed_airspeed_range_kts": (12, 18), "vc_drop_prob": 0.0}

PLANES = ["L17", "p51d", "DHC6", "Camel", "L410", "dr1", "wrightFlyer1903",
          "t6texan2", "J3Cub", "c310"]  # last 3 = known-good controls

for name in PLANES:
    try:
        env = MultiPlaneEnv({"planes": [name], **DEMO})
        obs, _ = env.reset(seed=0)
        for _ in range(60):
            obs, *_ = env.step(np.array([0, 0, 0, 0.85], dtype=np.float32))
        n_eng = env.fdm.get_propulsion().get_num_engines()
        print(f"OK   {name:16s} span {plane_span_ft(name):6.1f} ft  tau {env.taus[name]:.2f}  "
              f"engines {n_eng}  start airspeed {env.reset(seed=0)[0][8]:.1f}")
        env.close()
    except Exception as e:
        print(f"FAIL {name:16s} {str(e).splitlines()[-1][:90]}")