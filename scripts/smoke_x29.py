import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from envs.multi_plane_env import MultiPlaneEnv

JET_CFG = {
    "agent_hz": 60,
    "initial_airspeed_kts": 67,           # RC units; scaled x tau to about 200 kts real
    "airspeed_randomization_kts": 3,
    "wind_randomization_fps": 0,
    "initial_altitude_ft": 1100,          # RC units; scaled x tau^2 to about 10,000 ft
    "altitude_randomization_ft": 100,
    "departed_start_prob": 0.0,           # 0 = normal start, 1.0 = departed spawns
    "departed_airspeed_range_kts": (45, 60),
    "vc_drop_prob": 0.0,
}

for name in ("x29_like_12", "x29_like_24", "x29_like_36"):
    env = MultiPlaneEnv({"planes": [name], **JET_CFG})
    env.reset(seed=0)
    f = env.fdm
    print(f"\n{name}: tau={env.taus[name]}, sim steps/agent step={env.steps[name]}")
    for k in range(1, 101):
        _, _, term, trunc, info = env.step(np.array([0, 0, 0, 0.85], dtype=np.float32))
        if k % 20 == 0 or term or trunc:
            print(f"  t={k/20:.1f}s  alpha={f['aero/alpha-deg']:+6.1f}  pitch={f['attitude/theta-deg']:+6.1f}  "
                  f"kts={f['velocities/vc-kts']:5.0f}  alt={f['position/h-sl-ft']:6.0f}  "
                  f"thrust={f['propulsion/engine[0]/thrust-lbs']:6.0f}")
        if term or trunc:
            print("  ended:", info.get("termination_reason", "?"))
            break