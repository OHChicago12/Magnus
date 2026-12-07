import argparse, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ray.rllib.algorithms.ppo import PPOConfig
from envs.multi_plane_env import MultiPlaneEnv
from envs.baron_wrapper import BaronWrapper

RC_BASE = dict(
    agent_hz=60,
    initial_altitude_ft=500, altitude_randomization_ft=100,
    initial_airspeed_kts=30, airspeed_randomization_kts=4,
    departed_airspeed_range_kts=(12, 18),
    departed_yaw_rate_range=(1.5, 3.0),
    wind_randomization_fps=4,
)


class PlaneEnv(MultiPlaneEnv):
    def __init__(self, config=None):
        config = dict(config or {})
        plane = config.pop("plane", "Camel")
        super().__init__({**RC_BASE, "planes": [plane], **config})


class PlaneBaronEnv(BaronWrapper):
    def __init__(self, config=None):
        super().__init__(PlaneEnv(config))


p = argparse.ArgumentParser()
p.add_argument("--baron", action="store_true")
p.add_argument("--seed", type=int, default=None)
p.add_argument("--plane", default="Camel")
p.add_argument("--iterations", type=int, default=300)
p.add_argument("--checkpoint-dir", required=True)
a = p.parse_args()

ckpt_dir = os.path.abspath(a.checkpoint_dir)
config = (
    PPOConfig()
    .environment(PlaneBaronEnv if a.baron else PlaneEnv,
                 env_config={"plane": a.plane, "departed_start_prob": 0.5})
    .env_runners(num_env_runners=8)
    .debugging(seed=a.seed)
)
algo = config.build_algo()

for i in range(a.iterations):
    result = algo.train()
    print(f"Iteration {i}: episode_return_mean = "
          f"{result.get('env_runners', {}).get('episode_return_mean')}", flush=True)
    if (i + 1) % 10 == 0:
        algo.save(os.path.join(ckpt_dir, f"iter_{i + 1}"))

algo.save(os.path.join(ckpt_dir, "final"))
print("Done.")