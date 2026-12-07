import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from envs.jsbsim_env import JSBSimEnv
from baron.advisor import Baron

PULL_SIGN = -1   # flip to 1 if g does not rise during the pull

env = JSBSimEnv(initial_airspeed_kts=140, airspeed_randomization_kts=0)
obs, _ = env.reset(seed=0)
f = env.fdm
baron = Baron()
peak = 0.0
seen = set()

for i in range(200):
    elevator = PULL_SIGN * 1.0 if i >= 60 else 0.0
    obs, _, terminated, truncated, info = env.step([0, elevator, 0, 1.0])
    msg = baron.update(obs[0], obs[1], obs[2],
                       f["velocities/v-north-fps"], f["velocities/v-east-fps"],
                       f["velocities/v-down-fps"], info["g_load"])
    peak = max(peak, msg["g_load"])
    seen.add(msg["g_status"])
    if i >= 60 and i % 10 == 0:
        print(f"step {i:3d} | speed {obs[8]:5.1f} kts | g {msg['g_load']:5.2f} {msg['g_status']:7s} "
              f"| true alpha {obs[6]:5.1f} {msg['stall']}")
    if terminated or truncated:
        break

print(f"peak g {peak:.2f} | statuses seen: {sorted(seen)}")