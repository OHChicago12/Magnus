"""
Flies one policy in the sim and saves a flight log (CSV), one row per step:
step number, what the policy saw, what it commanded.

Run from repo root:
  PYTHONPATH=. python scripts/log_flight_sim.py --ckpt checkpoints_memexp/memory8_v5rob_s1/iter_1200 --plane J3Cub --seed 4000
"""
import argparse, csv, os, sys
import numpy as np
import torch
from ray.rllib.core.rl_module.rl_module import RLModule

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_memory_experiment_v8 import HistoryWrapper, HISTORY, ENV_KWARGS, HideChannels
from envs.multi_plane_env import MultiPlaneEnv

OBS_NAMES = ["phi", "theta", "psi", "p", "q", "r", "alpha", "beta", "vc"]
ACT_NAMES = ["aileron", "elevator", "rudder", "throttle"]
POSE_COLS = ["north_m", "east_m", "alt_m", "roll_deg", "pitch_deg", "yaw_deg"]
R_EARTH = 6371000.0


def find_fdm(obj, depth=0, seen=None):
    seen = seen if seen is not None else set()
    if id(obj) in seen or depth > 5:
        return None
    seen.add(id(obj))
    if hasattr(obj, "get_property_value"):
        return obj
    for v in getattr(obj, "__dict__", {}).values():
        r = find_fdm(v, depth + 1, seen)
        if r is not None:
            return r
    return None


def pose(fdm, lat0, lon0):
    g = fdm.get_property_value
    lat, lon = g("position/lat-gc-rad"), g("position/long-gc-rad")
    vals = (
        (lat - lat0) * R_EARTH,
        (lon - lon0) * R_EARTH * np.cos(lat0),
        g("position/h-sl-ft") * 0.3048,
        np.degrees(g("attitude/phi-rad")),
        np.degrees(g("attitude/theta-rad")),
        np.degrees(g("attitude/psi-rad")),
    )
    return [round(float(x), 3) for x in vals]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--plane", default="J3Cub")
    ap.add_argument("--seed", type=int, default=4000)
    ap.add_argument("--hide", nargs="*", default=[])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    kind = os.path.basename(os.path.dirname(os.path.normpath(a.ckpt))).split("_")[0]
    path = os.path.abspath(os.path.join(a.ckpt, "learner_group/learner/rl_module/default_policy"))
    module = RLModule.from_checkpoint(path)
    base = MultiPlaneEnv({**ENV_KWARGS, "planes": [a.plane]})
    if a.hide:
        base = HideChannels(base, a.hide)
    env = HistoryWrapper(base, HISTORY[kind])
    od, ad = env.od, env.ad
    low, high = env.action_space.low, env.action_space.high
    obs_cols = OBS_NAMES if od == len(OBS_NAMES) else [f"obs{i}" for i in range(od)]
    act_cols = ACT_NAMES if ad == len(ACT_NAMES) else [f"act{i}" for i in range(ad)]

    os.makedirs("logs/flights", exist_ok=True)
    out = f"logs/flights/{a.plane}_{kind}{a.tag}_{a.seed}.csv"
    obs, _ = env.reset(seed=a.seed)
    fdm = find_fdm(env)
    assert fdm is not None, "no JSBSim object found on env"
    lat0 = fdm.get_property_value("position/lat-gc-rad")
    lon0 = fdm.get_property_value("position/long-gc-rad")
    step, done, info = 0, False, {}
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step"] + obs_cols + act_cols + POSE_COLS)
        while not done:
            with torch.no_grad():
                o = module.forward_inference({"obs": torch.from_numpy(obs)[None]})
            act = np.clip(o["action_dist_inputs"][0].numpy()[:ad], low, high)
            seen = obs[-(od + ad):-ad]  # newest sensor reading the policy saw
            w.writerow([step] + [round(float(x), 5) for x in seen] + [round(float(x), 5) for x in act] + pose(fdm, lat0, lon0))
            obs, _, term, trunc, info = env.step(act)
            done = term or trunc
            step += 1
    print(f"saved {out} ({step} steps), outcome: {info.get('termination_reason')}")


if __name__ == "__main__":
    main()